<script>
  // One step of a workflow that a person answers about the slide on screen,
  // as the Mac app's window for it: why the slide is here, what was measured,
  // the questions, and on to the next slide that waits.
  import { go, href, route } from "../lib/router.svelte.js";
  import { answer, checks, loadChecks, waiting, waits } from "../lib/checks.svelte.js";
  import { say, tell, ui } from "../lib/shell.svelte.js";
  let { project, slide, step } = $props();

  // Each check starts at its top, however far down the last one was read.
  let root = $state();
  $effect(() => {
    if (slide && route.check) root?.closest(".scroll")?.scrollTo(0, 0);
  });

  const words = (s) => s[0].toUpperCase() + s.slice(1);
  let given = $state({});
  let busy = $state(false);
  // What was measured again is looked at afresh.
  $effect.pre(() => {
    given = step.state === "stale" ? {} : structuredClone($state.snapshot(step.answers));
  });

  const HERE = ["choice", "checklist", "text", "number"];
  const elsewhere = $derived(step.items.some((i) => !HERE.includes(i.type)));
  const choice = $derived(step.items.find((i) => i.type === "choice"));
  const verdict = $derived(choice && given[choice.id]);
  // The rest is asked once the main question is answered. A slide that is
  // accepted needs no reasons.
  const shown = $derived(step.items.filter((i) => i === choice || !choice || (verdict && !(i.type === "checklist" && verdict === "accept"))));
  const empty = (v) => v == null || v === "" || v.length === 0;
  const ready = $derived(shown.every((i) => i.optional || !empty(given[i.id])));

  // A step's name ends in a colon; with one step there is nothing to tell apart.
  const names = $derived(step.facts.filter((f) => f.endsWith(":")));
  const facts = $derived(step.facts.filter((f) => names.length > 1 || !f.endsWith(":")));
  const parts = (f) => {
    const at = f.indexOf(": ");
    return at < 0 ? [f, ""] : [f.slice(0, at), f.slice(at + 2)];
  };

  const rest = $derived(waiting(project, step, slide));
  const before = $derived(checks.last?.workflow === step.workflow && checks.last.project === project && checks.last.slide !== slide ? checks.last : null);
  const answered = $derived(choice && step.answers[choice.id] ? words(step.answers[choice.id]) : "Answered");
  const by = $derived(step.agent ? `${step.by} (an agent)` : step.by);

  function flip(item, option) {
    const now = given[item.id] ?? [];
    given[item.id] = now.includes(option) ? now.filter((o) => o !== option) : [...now, option];
  }
  async function save() {
    busy = true;
    const [at, name] = [slide, ui.slides.find((s) => String(s.id) === slide)?.name ?? "The slide"];
    const answers = Object.fromEntries(shown.map((i) => [i.id, given[i.id]]).filter(([, v]) => !empty(v)));
    try {
      await answer(project, at, step, answers);
      const said = verdict ? words(verdict) : "Saved";
      checks.last = { project, workflow: step.workflow, slide: at, name, said };
      const next = waiting(project, step, at)[0];
      tell(`${name}: ${said}`);
      // Another slide may have been opened meanwhile.
      if (slide === at) {
        if (next) go(href.check(project, next.slide));
        else await loadChecks(project, at);
      }
    } catch (e) {
      say(e);
    }
    busy = false;
  }
</script>

<section class="check" bind:this={root} aria-label={`${step.step_name}: ${step.workflow_name}`}>
  <p class="top"><b>{step.step_name}</b><small>{step.workflow_name}{#if waits(step)}{" · "}{rest.length ? `${rest.length} more after this one` : "the last one waiting for you"}{/if}</small></p>
  {#if step.state === "stale"}<p class="why">Measured again since {by} answered: check it again.</p>
  {:else if step.state === "done"}<p class="done">{answered} by {by}.{step.may_answer ? " You can still change it." : ""}</p>
  {:else if step.note}<p class="why">{step.note}</p>{/if}
  {#if waits(step)}{#each step.outside as o (o)}<p class="why">{o}</p>{/each}{/if}
  {#if facts.length}
    <dl>
      {#each facts as f, i (i)}{@const [name, value] = parts(f)}{#if value}<div><dt>{name}</dt><dd>{value}</dd></div>{:else}<div class="wide"><dt>{f}</dt></div>{/if}{/each}
    </dl>
  {/if}
  {#if elsewhere}
    <p class="facts">This step is answered in the Mac app, connected to this server.</p>
  {:else if !step.may_answer}
    <p class="facts">Only this workflow's reviewers can answer.</p>
  {:else}
    {#each shown as item (item.id)}
      {#if item.type === "choice"}
        <div class="choices" role="group" aria-label={item.question}>
          {#each item.options as o (o)}<button aria-pressed={given[item.id] === o} onclick={() => (given[item.id] = o)}>{words(o)}</button>{/each}
        </div>
      {:else if item.type === "checklist"}
        <div class="chips" role="group" aria-label={item.question}>
          {#each item.options as o (o)}<button aria-pressed={(given[item.id] ?? []).includes(o)} onclick={() => flip(item, o)}>{words(o)}</button>{/each}
        </div>
      {:else}
        <label>{item.question ?? words(item.id)}{item.optional ? " (optional)" : ""}<input type={item.type === "number" ? "number" : "text"} bind:value={given[item.id]} /></label>
      {/if}
    {/each}
    <div class="line">
      {#if verdict || !choice}<button class="solid" disabled={busy || !ready} onclick={save}>{rest.length && waits(step) ? "Save and go to the next slide" : "Save"}</button>{/if}
      {#if !waits(step)}{#if rest.length}<a class="quiet" href={href.check(project, rest[0].slide)}>Next slide to check</a>{:else}<a class="quiet" href={href.work()}>Nothing left here. Back to Work</a>{/if}{/if}
    </div>
  {/if}
  {#if before}<a class="quiet back" href={href.check(project, before.slide)}>Back to {before.name} ({before.said})</a>{/if}
  {#if step.help}<p class="facts">{step.help}</p>{/if}
</section>

<style>
  .check { display: grid; gap: 10px; padding-bottom: 12px; border-bottom: 1px solid var(--line); }
  .top small { display: block; color: var(--soft); overflow-wrap: anywhere; }
  .why { color: #f0d68a; font-size: 13.5px; }
  .done { color: var(--acc); font-size: 13.5px; }
  dl { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 14px; margin: 0; font-size: 13px; }
  dt { color: var(--soft); } dd { margin: 0; font-weight: 600; font-variant-numeric: tabular-nums; }
  .wide { grid-column: 1 / -1; }
  .choices { display: grid; grid-auto-flow: column; grid-auto-columns: 1fr; gap: 6px; }
  .choices button { min-height: 44px; background: var(--raise); border-radius: 8px; font-weight: 600; }
  .choices button:hover { background: #373c40; }
  .choices button[aria-pressed="true"] { background: var(--acc); color: #0c1a17; }
  label { display: grid; gap: 5px; color: var(--soft); font-size: 13px; }
  input { background: var(--raise); border: 1px solid var(--line); border-radius: 7px; padding: 8px; color: var(--text); width: 100%; font-size: 16px; }
  .line { flex-wrap: wrap; }
  .solid { min-height: 44px; } .solid:disabled { opacity: .5; }
  .back { justify-self: start; overflow-wrap: anywhere; }
  a.quiet { display: inline-flex; align-items: center; }
</style>
