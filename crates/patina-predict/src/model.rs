//! Attention pooling (Ilse et al. 2018, doi:10.48550/arXiv.1802.04712, with
//! its gate): each tile gets a weight, the tiles are averaged by weight, and
//! the outcome is read from the average. The weights add up to 1, and say
//! which tiles the answer rests on.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{D, DType, Device, Tensor, Var};
use candle_nn::ops;
use patina_stats::Rng;

type Result<T> = std::result::Result<T, String>;

pub(crate) fn e(err: candle_core::Error) -> String {
    err.to_string()
}

/// The tiles of one patient, all their slides together.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tiles {
    /// Numbers per tile.
    pub dim: usize,
    pub features: Vec<f32>,
}

impl Tiles {
    pub fn len(&self) -> usize {
        self.features.len() / self.dim.max(1)
    }

    pub fn is_empty(&self) -> bool {
        self.features.is_empty()
    }

    /// `n` of them, drawn at random; all, if there are no more.
    pub fn some(self, n: usize, rng: &mut Rng) -> Tiles {
        if self.len() <= n {
            return self;
        }
        let mut order: Vec<usize> = (0..self.len()).collect();
        for i in 0..n {
            let j = i + rng.below(order.len() - i);
            order.swap(i, j);
        }
        let row = |i: &usize| &self.features[i * self.dim..][..self.dim];
        Tiles {
            dim: self.dim,
            features: order[..n].iter().flat_map(row).copied().collect(),
        }
    }

    fn tensor(&self, device: &Device) -> candle_core::Result<Tensor> {
        Tensor::from_slice(&self.features, (self.len(), self.dim), device)
    }
}

/// A layer's weights and what it adds. `weigh` adds nothing: the tiles'
/// weights add up to 1 whatever it were, so it could only drift.
struct Layer(Var, Option<Var>);

impl Layer {
    fn on(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = x.matmul(&self.0.t()?)?;
        match &self.1 {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

/// The names of the layers, as they are in the file.
const LAYERS: [&str; 5] = ["project", "tanh", "gate", "weigh", "answer"];

/// The network.
pub struct Attention {
    /// In the order of [`LAYERS`].
    layers: [Layer; 5],
    device: Device,
}

impl Attention {
    /// Sizes of the layers for tiles of `dim` numbers, brought down to
    /// `hidden`.
    pub fn sizes(dim: usize, hidden: usize) -> [(usize, usize); 5] {
        let inner = hidden.div_ceil(2);
        [
            (dim, hidden),
            (hidden, inner),
            (hidden, inner),
            (inner, 1),
            (hidden, 1),
        ]
    }

    /// A network that knows nothing yet. Its weights start as PyTorch's do.
    pub fn new(sizes: [(usize, usize); 5], rng: &mut Rng, device: &Device) -> Result<Self> {
        Self::with(device, |i, name| {
            let (from, to) = sizes[i];
            let reach = 1.0 / (from as f64).sqrt();
            let shape = if name == "weight" {
                vec![to, from]
            } else {
                vec![to]
            };
            let mut one = || ((2.0 * share(rng) - 1.0) * reach) as f32;
            let v: Vec<f32> = (0..shape.iter().product()).map(|_| one()).collect();
            Tensor::from_vec(v, shape, device).map_err(e)
        })
    }

    fn with(device: &Device, mut get: impl FnMut(usize, &str) -> Result<Tensor>) -> Result<Self> {
        let mut layers = Vec::new();
        for (i, layer) in LAYERS.iter().enumerate() {
            let mut var = |name| Var::from_tensor(&get(i, name)?).map_err(e);
            let bias = (*layer != "weigh").then(|| var("bias"));
            layers.push(Layer(var("weight")?, bias.transpose()?));
        }
        let layers = layers.try_into().map_err(|_| "five layers".to_owned())?;
        let device = device.clone();
        Ok(Self { layers, device })
    }

    pub fn vars(&self) -> Vec<Var> {
        let each = |l: &Layer| std::iter::once(l.0.clone()).chain(l.1.clone());
        self.layers.iter().flat_map(each).collect()
    }

    /// The answer for one patient, before it is made a probability, and the
    /// weight of each tile. `drop` is the share of numbers left out while
    /// learning, and what draws them.
    pub fn forward(
        &self,
        tiles: &Tiles,
        drop: Option<(f64, &mut Rng)>,
    ) -> Result<(Tensor, Tensor)> {
        self.run(tiles, drop).map_err(e)
    }

    fn run(
        &self,
        tiles: &Tiles,
        mut drop: Option<(f64, &mut Rng)>,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let mut dropped = |x: Tensor| match &mut drop {
            None => Ok(x),
            Some((p, rng)) => {
                let keep = (1.0 / (1.0 - *p)) as f32;
                let mut one = |_| if share(rng) < *p { 0.0 } else { keep };
                let mask: Vec<f32> = (0..x.elem_count()).map(&mut one).collect();
                let mask = Tensor::from_vec(mask, x.shape(), x.device())?;
                x * mask
            }
        };
        let [project, tanh, gate, weigh, answer] = &self.layers;
        let x = project.on(&tiles.tensor(&self.device)?)?.relu()?;
        let x = dropped(x)?;
        let a = (tanh.on(&x)?.tanh()? * ops::sigmoid(&gate.on(&x)?)?)?;
        let a = ops::softmax(&weigh.on(&a)?.t()?, D::Minus1)?;
        let all = dropped(a.matmul(&x)?)?;
        Ok((answer.on(&all)?.squeeze(1)?, a.squeeze(0)?))
    }

    /// How likely the outcome is, by this network, and the weight of each
    /// tile.
    pub fn predict(&self, tiles: &Tiles) -> Result<(f64, Vec<f32>)> {
        let _turn = patina_analysis::device::turn();
        let (answer, weights) = self.forward(tiles, None)?;
        let answer = answer.to_vec1::<f32>().map_err(e)?[0];
        Ok((logistic(answer.into()), weights.to_vec1().map_err(e)?))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let mut all: HashMap<String, Tensor> = HashMap::new();
        for (name, Layer(w, b)) in LAYERS.iter().zip(&self.layers) {
            all.insert(format!("{name}.weight"), w.as_tensor().clone());
            if let Some(b) = b {
                all.insert(format!("{name}.bias"), b.as_tensor().clone());
            }
        }
        candle_core::safetensors::save(&all, path).map_err(e)
    }

    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let bad = |what: &str| format!("{}: {what}", path.display());
        let all = candle_core::safetensors::load(path, device).map_err(|x| bad(&x.to_string()))?;
        Self::with(device, |i, name| {
            let name = format!("{}.{name}", LAYERS[i]);
            let t = all.get(&name).ok_or_else(|| bad(&format!("no {name}")))?;
            t.to_dtype(DType::F32).map_err(e)
        })
    }
}

/// A number from 0 up to 1.
pub(crate) fn share(rng: &mut Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

pub(crate) fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
