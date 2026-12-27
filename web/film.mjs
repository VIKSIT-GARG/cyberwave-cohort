// Render the film: node film.mjs URL OUT.mp4 [workers] [fps]. Needs Playwright and ffmpeg.
import { createRequire } from "node:module";
import { spawn, execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
const { chromium } = createRequire(import.meta.url)("playwright");
const [, , url, out, workers = "2", fps = "24"] = process.argv, W = +workers, F = +fps;
const args = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"];
const parts = await Promise.all([...Array(W).keys()].map(async (w) => {
  const b = await chromium.launch({ args }), p = await b.newPage({ viewport: { width: 1920, height: 1080 } });
  await p.goto(url); await p.waitForFunction(() => window.film, null, { timeout: 120000 });
  const n = Math.round((await p.evaluate(() => film.duration)) * F), a = Math.floor((n * w) / W), z = Math.floor((n * (w + 1)) / W), f = `${out}.${w}.mp4`;
  if (!w) console.log("seconds", n / F, "frames", n);
  const ff = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", `${F}`, "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", f]);
  for (let i = a; i < z; i++) {
    await p.evaluate((t) => film.seek(t), i / F);
    if (!ff.stdin.write(await p.screenshot({ type: "jpeg", quality: 93 }))) await new Promise((r) => ff.stdin.once("drain", r));
    if (i % 100 === 0) console.log(w, i - a, "/", z - a);
  }
  ff.stdin.end(); await new Promise((r) => ff.on("close", r)); await b.close(); return f;
}));
writeFileSync(`${out}.txt`, parts.map((f) => `file '${f}'`).join("\n"));
execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", `${out}.txt`, "-c", "copy", "-movflags", "+faststart", out]);
console.log("done", out);
