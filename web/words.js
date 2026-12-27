// The sentences shown beside each moment. Shared by the page and the film.
export const CAUSE = { slippery: "slipping grip", unbalanced: "unbalanced item", moved: "moved item", blocked: "blocked bin", wrong_item: "wrong item" };
export const STEP = { act: "Act", notice: "Notice", understand: "Understand", rehearse: "Rehearse", choose: "Rehearse", correct: "Correct", done: "Correct" };
const AL = { "-16": "grasp nearer one end", 16: "grasp nearer the other end" };
export function fixText(f, short) {
  const p = [`${f.grip} grip`, `${f.speed} speed`];
  if (f.along_mm) p.push(short ? "off-centre" : AL[f.along_mm]);
  if (f.spot !== "centre") p.push(f.spot === "left" || f.spot === "right" ? `drop on its ${f.spot}` : `drop at ${f.spot}`);
  if (f.remove_first !== "none") p.push(`take ${f.remove_first} out first`);
  return p.join(", ");
}
const robots = (s) => s.replace(/the (left|right) bin/, "the robot's $1 bin");
export function say(ep, seg) {
  const r = ep.rounds[seg.round], n = r?.table?.reduce((a, x) => a + x.tries, 0);
  const again = seg.round > 0;
  switch (seg.kind) {
    case "act": return { h: robots(ep.instruction), p: "The real robot tries it the ordinary way. Left and right are the robot's own, as it faces you." };
    case "notice": return r.trip !== null
      ? { h: "The grip failed.", p: "A tiny model reading only the motors noticed, so the robot stopped by itself." }
      : { h: "The motors felt fine. The camera disagrees.", p: "The arm finished its motion, but the task is not done." };
    case "understand": return { h: `The vision model blames: ${CAUSE[r.vlm.cause]}.`, p: r.vlm.seen, image: r.image, fixes: r.vlm.fixes };
    case "rehearse": return seg.more
      ? { h: "None was convincing, so the twin tries its own variations.", p: "Each column is one more fix, practised in the same six imagined worlds." }
      : { h: "Before moving, it practises.", p: `Each column is one fix. Each table is a digital twin with slightly different guesses about what cannot be seen, such as friction.${r.widened ? " The model's explanation could not recreate the failure, so other causes are included too." : ""}` };
    case "choose": {
      const b = r.fix && r.table.find((x) => JSON.stringify(x.fix) === JSON.stringify(r.fix));
      return b ? { h: `Best fix: ${fixText(b.fix)}.`, p: `It worked in ${b.wins} of ${b.tries} rehearsals, out of ${n} rehearsals in all.` }
        : { h: "No fix worked often enough.", p: "So the robot asks a person instead of guessing." };
    }
    case "correct": return { h: again ? "It tries again for real." : "Now for real.", p: fixText(ep.rounds[seg.round].fix)[0].toUpperCase() + fixText(ep.rounds[seg.round].fix).slice(1) + "." };
    case "done": return ep.success ? { h: "Done.", p: `The ${ep.target} item is in the robot's ${ep.bin} bin, undamaged.`, ok: true }
      : { h: ep.asked_human ? "It asks a person for help." : "It did not recover this time.", p: "Not every failure can be fixed by the robot alone.", ok: false };
  }
}
