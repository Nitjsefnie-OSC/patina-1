//! Teaching the network.

use candle_core::{Device, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};
use patina_stats::Rng;

use crate::model::{Attention, Tiles, e};

type Result<T> = std::result::Result<T, String>;

/// How the network learns. Nothing here is chosen by looking at the patients
/// it is tried on: it always goes through all its rounds.
#[derive(Debug, Clone, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Learning {
    /// Times each patient is seen.
    pub rounds: usize,
    /// How far each step goes at first; it falls to 0 along a cosine.
    pub rate: f64,
    pub weight_decay: f64,
    /// Share of numbers left out at random while learning.
    pub dropout: f64,
    /// Numbers a tile is brought down to.
    pub hidden: usize,
    /// Most tiles of a patient seen in one round, drawn anew each time.
    pub tiles: usize,
}

impl Default for Learning {
    fn default() -> Self {
        Self {
            rounds: 20,
            rate: 1e-4,
            weight_decay: 1e-5,
            dropout: 0.25,
            hidden: 512,
            tiles: 4096,
        }
    }
}

impl Learning {
    pub fn check(&self) -> Result<()> {
        let ok = self.rounds > 0
            && self.tiles > 0
            && (1..=8192).contains(&self.hidden)
            && self.rate > 0.0
            && self.rate.is_finite()
            && self.weight_decay >= 0.0
            && self.weight_decay.is_finite()
            && (0.0..1.0).contains(&self.dropout);
        ok.then_some(())
            .ok_or_else(|| "learning: a setting is out of range".into())
    }
}

/// How wrong an answer is, before it is made a probability: the binary
/// cross-entropy.
fn loss(answer: &Tensor, positive: bool) -> candle_core::Result<Tensor> {
    // log(1 + exp(-x)) for a positive patient, without overflow.
    let x = if positive {
        answer.neg()?
    } else {
        answer.clone()
    };
    let far = (x.abs()?.neg()?.exp()? + 1.0)?.log()?;
    (x.relu()? + far)?.sum_all()
}

fn optimizer(net: &Attention, how: &Learning) -> Result<AdamW> {
    let params = ParamsAdamW {
        lr: how.rate,
        weight_decay: how.weight_decay,
        ..ParamsAdamW::default()
    };
    AdamW::new(net.vars(), params).map_err(e)
}

/// One step on one patient. Returns the loss before it.
fn step(
    net: &Attention,
    by: &mut AdamW,
    tiles: &Tiles,
    positive: bool,
    drop: Option<(f64, &mut Rng)>,
) -> Result<f64> {
    let _turn = patina_analysis::device::turn();
    let loss = loss(&net.forward(tiles, drop)?.0, positive).map_err(e)?;
    by.backward_step(&loss).map_err(e)?;
    let loss = loss.to_scalar::<f32>().map_err(e)?;
    Ok(loss.into())
}

/// Teach a new network the outcome of `patients`, each a number that `read`
/// gives the tiles of. The same seed gives the same network on the same
/// computer. `said` hears of each round and its mean loss.
pub fn teach(
    patients: &[(usize, bool)],
    read: &(dyn Fn(usize) -> Result<Tiles> + Sync),
    how: &Learning,
    seed: u64,
    device: &Device,
    said: &mut dyn FnMut(usize, f64),
) -> Result<Attention> {
    let mut rng = Rng::new(seed);
    let (first, _) = patients.first().ok_or("nobody to learn from")?;
    let net = Attention::new(
        Attention::sizes(read(*first)?.dim, how.hidden),
        &mut rng,
        device,
    )?;
    let mut by = optimizer(&net, how)?;
    let mut order = patients.to_vec();
    let steps = (how.rounds * order.len()) as f64;
    let mut done = 0;
    for round in 0..how.rounds {
        rng.shuffle(&mut order);
        let mut sum = 0.0;
        // The next patient's file is read while the network learns.
        let read_ahead = |send: std::sync::mpsc::SyncSender<Result<Tiles>>, order: &[_]| {
            for (p, _) in order {
                let p: &usize = p;
                if send.send(read(*p)).is_err() {
                    break;
                }
            }
        };
        std::thread::scope(|s| {
            let (send, next) = std::sync::mpsc::sync_channel(2);
            let order = &order;
            s.spawn(move || read_ahead(send, order));
            for (_, positive) in order {
                let tiles = next.recv().map_err(|e| e.to_string())??;
                let tiles = tiles.some(how.tiles, &mut rng);
                let along = std::f64::consts::PI * f64::from(done) / steps;
                by.set_learning_rate(how.rate * 0.5 * (1.0 + along.cos()));
                let drop = (how.dropout > 0.0).then_some((how.dropout, &mut rng));
                sum += step(&net, &mut by, &tiles, *positive, drop)?;
                done += 1;
            }
            Ok::<_, String>(())
        })?;
        let mean = sum / order.len() as f64;
        if !mean.is_finite() {
            return Err("the network stopped learning: its error is no longer a number".into());
        }
        said(round + 1, mean);
    }
    Ok(net)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// Numbers from `scripts/make-attention-fixture.py`, made with PyTorch.
    fn fixture() -> Value {
        serde_json::from_str(include_str!("../tests/data/attention.json")).unwrap()
    }

    fn numbers(v: &Value) -> Vec<f32> {
        let v = v.as_array().unwrap().iter();
        v.map(|x| x.as_f64().unwrap() as f32).collect()
    }

    fn close(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}");
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < 2e-5, "{what}: {a} is not {b}");
        }
    }

    #[test]
    fn it_answers_and_learns_as_pytorch_does() {
        let f = fixture();
        let dir = tempfile::tempdir().unwrap();
        let at = dir.path().join("a.safetensors");
        let cpu = Device::Cpu;
        let weights = |v: &Value| {
            let one = |(name, t): (&String, &Value)| {
                let shape: Vec<usize> = serde_json::from_value(t["shape"].clone()).unwrap();
                let t = Tensor::from_vec(numbers(&t["values"]), shape, &cpu).unwrap();
                (name.clone(), t)
            };
            let all = v.as_object().unwrap().iter().map(one);
            all.collect::<std::collections::HashMap<_, _>>()
        };
        candle_core::safetensors::save(&weights(&f["before"]), &at).unwrap();
        let net = Attention::load(&at, &cpu).unwrap();
        let bags = f["patients"].as_array().unwrap();
        let tiles = |b: &Value| Tiles {
            dim: 8,
            features: numbers(&b["tiles"]),
        };
        for b in bags {
            let (answer, weights) = net.forward(&tiles(b), None).unwrap();
            close(&answer.to_vec1().unwrap(), &numbers(&b["answer"]), "answer");
            close(
                &weights.to_vec1().unwrap(),
                &numbers(&b["weights"]),
                "weights",
            );
        }
        let how = Learning {
            rate: 0.01,
            weight_decay: 0.1,
            ..Learning::default()
        };
        let mut by = optimizer(&net, &how).unwrap();
        for b in bags.iter().chain(bags) {
            let positive = b["positive"].as_bool().unwrap();
            step(&net, &mut by, &tiles(b), positive, None).unwrap();
        }
        net.save(&at).unwrap();
        let after = candle_core::safetensors::load(&at, &cpu).unwrap();
        for (name, t) in weights(&f["after"]) {
            let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            close(&flat(&after[&name]), &flat(&t), &name);
        }
    }

    #[test]
    fn the_same_seed_gives_the_same_network() {
        let read = |p: usize| {
            let mut rng = Rng::new(p as u64);
            let mut one = || crate::model::share(&mut rng) as f32;
            Ok(Tiles {
                dim: 4,
                features: (0..40).map(|_| one()).collect(),
            })
        };
        let how = Learning {
            rounds: 2,
            tiles: 6,
            ..Learning::default()
        };
        let p = [(0, true), (1, false), (2, true)];
        let run = |seed| {
            let net = teach(&p, &read, &how, seed, &Device::Cpu, &mut |_, _| {}).unwrap();
            net.predict(&read(9).unwrap()).unwrap()
        };
        assert_eq!(run(1), run(1));
        assert_ne!(run(1), run(2));
        let failing = |_| Err("gone".to_owned());
        assert!(teach(&p, &failing, &how, 1, &Device::Cpu, &mut |_, _| {}).is_err());
    }

    #[test]
    fn far_answers_have_a_finite_loss() {
        for x in [-200f32, 0.0, 200.0] {
            let x = Tensor::from_vec(vec![x], 1, &Device::Cpu).unwrap();
            for positive in [true, false] {
                let l = loss(&x, positive).unwrap().to_scalar::<f32>().unwrap();
                assert!(l.is_finite() && l >= 0.0);
            }
        }
    }
}
