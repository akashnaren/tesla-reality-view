#!/usr/bin/env bun
// Before/after check of the night toggle on scenes recorded at night and by day, with and without a sky panorama.
//
//   bun tools/night-check.ts [--base <git ref>] [--out <dir>]
//
// Renders the same fixed chase poses with the viewer of --base (default: the merge base with origin/main) and with
// the working tree's, night toggle off and on, through tools/capture.ts, and writes the frames, labelled sheets and
// metrics.json to --out (default viewer/out/night-check). Exits 1 when the working tree
//   - darkens a night recording again when the toggle is on,
//   - shows a night recording without a panorama (map.json's sky_luma only) under a bright sky,
//   - loses the car's night fill on a night recording, or
//   - changes any day frame, or the night recording with a panorama and the toggle off (the car aside), against --base.
//
// All scenes are SYNTHETIC: one straight street, written here from fixed formulas, with the same geometry in each.
// "Recorded at night" means its colours and its sky panorama are dark before the viewer sees them. They exercise the
// splat, ground atlas, sky, haze and apron paths; they say nothing about reconstruction quality, camera noise, glare
// or whether a real night sky passes the viewer's night test (render/sky.ts).
//
// Without a GPU: RS_ANGLE=swiftshader. RS_CHROME is the browser (see tools/capture.ts).

import { spawn, spawnSync } from "node:child_process";
import { mkdirSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import sharp from "sharp";

const HERE = import.meta.dir;
const REPO = path.resolve(HERE, "../..");
const arg = (k: string) => {
  const i = process.argv.indexOf(k);
  return i >= 0 ? process.argv[i + 1] : undefined;
};
const git = (...a: string[]) => {
  const r = spawnSync("git", a, { cwd: REPO, encoding: "utf8" });
  if (r.status !== 0) throw new Error(`git ${a.join(" ")}: ${r.stderr}`);
  return r.stdout.trim();
};
const BASE = git("rev-parse", "--short", arg("--base") ?? git("merge-base", "HEAD", "origin/main"));
const OUT = path.resolve(arg("--out") ?? path.join(HERE, "../out/night-check"));
const SCENES = path.join(OUT, "scenes"), FRAMES = path.join(OUT, "frames");
const W = 960, H = 540, T = 6;

type RGB = [number, number, number];
type Light = "day" | "night";
/** "-nosky": no panorama, as the preview pipeline publishes; only the measured sky luminance */
type Capture = Light | `${Light}-nosky`;
const CAPTURES: Capture[] = ["day", "night", "day-nosky", "night-nosky"];
const lightOf = (c: Capture): Light => (c.startsWith("night") ? "night" : "day");

// ---------------------------------------------------------------- the synthetic street (x along the road, metres)

const hash = (x: number, y: number) => {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return s - Math.floor(s);
};
const LAMPS = Array.from({ length: 10 }, (_, i) => ({ x: 8 + i * 26, y: i % 2 ? 7.6 : -7.6 }));

/** surface colour as the recording camera would store it: code values, day or street-lit night */
function recorded(albedo: RGB, x: number, y: number, z: number, light: Light): RGB {
  if (light === "day") return albedo;
  // lamps at 7 m (warm), the recording car's own low beams along its lane, a little sky glow
  let lamp = 0;
  for (const l of LAMPS) lamp += 13 / ((x - l.x) ** 2 + (y - l.y) ** 2 + (z - 7) ** 2 + 8);
  const beam = z < 1 ? 0.13 * Math.exp(-((y / 2.6) ** 2)) : 0.02;
  const E: RGB = [0.007 + lamp * 0.42 + beam, 0.008 + lamp * 0.33 + beam, 0.013 + lamp * 0.21 + beam * 0.95];
  return albedo.map((a, i) => Math.min(1, (a ** 2.2 * E[i]) ** (1 / 2.2))) as RGB;
}

function groundAlbedo(x: number, y: number): RGB {
  const n = 0.95 + 0.1 * hash(Math.floor(x * 9), Math.floor(y * 9));
  const a = Math.abs(y);
  if (a < 5.6) {
    if (Math.abs(a - 5.3) < 0.08 || (Math.abs(a - 1.8) < 0.07 && ((x % 9) + 9) % 9 < 3)) return [0.86, 0.86, 0.84];
    return [0.42 * n, 0.42 * n, 0.42 * n];
  }
  if (a < 8.5) return [0.64 * n, 0.63 * n, 0.6 * n];
  return [0.36 * n, 0.42 * n, 0.27 * n];
}

const PROPS = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"];
class Tile {
  readonly rows: number[] = [];
  readonly lo = [Infinity, Infinity, Infinity];
  readonly hi = [-Infinity, -Infinity, -Infinity];
  add(p: RGB, sigma: RGB, c: RGB) {
    const dc = c.map((v) => (v - 0.5) / 0.28209479177387814);
    this.rows.push(...p, ...dc, Math.log(0.97 / 0.03), ...sigma.map(Math.log), 1, 0, 0, 0);
    p.forEach((v, i) => {
      this.lo[i] = Math.min(this.lo[i], v);
      this.hi[i] = Math.max(this.hi[i], v);
    });
  }
  get count() {
    return this.rows.length / PROPS.length;
  }
  ply() {
    const head = `ply\nformat binary_little_endian 1.0\nelement vertex ${this.count}\n${PROPS.map((p) => `property float ${p}`).join("\n")}\nend_header\n`;
    return Buffer.concat([Buffer.from(head), Buffer.from(new Float32Array(this.rows).buffer)]);
  }
}

function streetTiles(light: Light) {
  const ground = new Tile(), objects = new Tile();
  for (let x = -30; x < 170; x += 0.4) for (let y = -26; y < 26; y += 0.4) ground.add([x, y, 0], [0.24, 0.24, 0.01], recorded(groundAlbedo(x, y), x, y, 0, light));
  // facades 14 m either side, some windows lit at night
  for (const side of [-1, 1]) for (let x = -10; x < 150; x += 0.4) {
    const house = Math.floor((x + 10) / 16);
    if ((((x + 10) % 16) + 16) % 16 > 13) continue;
    const wall = ([[0.7, 0.62, 0.5], [0.58, 0.38, 0.32], [0.66, 0.67, 0.66]] as RGB[])[(house + (side > 0 ? 1 : 0)) % 3];
    for (let z = 0.2; z < 7.5; z += 0.4) {
      const window = x % 3.2 > 1.6 && z % 3 > 1.2 && z % 3 < 2.5;
      const lit = light === "night" && window && hash(Math.floor(x / 3.2), Math.floor(z / 3) + side * 7) > 0.6;
      objects.add([x, side * 14, z], [0.24, 0.02, 0.24], lit ? [0.93, 0.74, 0.44] : recorded(window ? [0.2, 0.25, 0.29] : wall, x, side * 14, z, light));
    }
  }
  for (const l of LAMPS) {
    for (let z = 0; z < 7; z += 0.2) objects.add([l.x, l.y, z], [0.07, 0.07, 0.14], recorded([0.5, 0.5, 0.5], l.x, l.y, z, light));
    objects.add([l.x, l.y - Math.sign(l.y) * 0.4, 7], [0.16, 0.34, 0.07], light === "night" ? [1, 0.94, 0.78] : [0.75, 0.75, 0.72]);
  }
  return { ground, objects };
}

async function writeScene(capture: Capture) {
  const light = lightOf(capture);
  const dir = path.join(SCENES, `synthetic-${capture}`);
  for (const d of ["tiles", "ground/tiles", "rsb"]) mkdirSync(path.join(dir, d), { recursive: true });
  const json = (f: string, v: unknown) => writeFileSync(path.join(dir, f), JSON.stringify(v));
  const t = Array.from({ length: 121 }, (_, i) => i / 10);
  json("drive.json", { fps: 10, duration: 12, origin: { lat: 0, lon: 0 }, t, x: t.map((v) => v * 6), y: t.map(() => 0), yaw: t.map(() => 0), speed: t.map(() => 6) });
  const tiles = Object.entries(streetTiles(light)).map(([layer, tile]) => {
    writeFileSync(path.join(dir, `tiles/${layer}.ply`), tile.ply());
    return { id: layer, kind: "static", layer, file: `tiles/${layer}.ply`, count: tile.count, bbox: [...tile.lo, ...tile.hi], t_min: 0, t_max: 12 };
  });
  json("map.json", { t_end: 12, tiles, ...(capture === light ? { sky: "sky.png" } : { sky: null, sky_luma: light === "day" ? 0.7 : 0.07 }) });
  // a fixed white balance, so nothing depends on what the viewer estimates while tiles load
  json("rsb/index.json", { v: 1, tiles: {}, objects: false, generated: false, photo: false, ground: true, grade: { gains: [1, 1, 1], road: recorded([0.42, 0.42, 0.42], 40, 0, 0, light), samples: 1 } });

  // the ground atlas on the near road only; the rest of the ground stays splats, so both paths are in every frame
  const E = 10.24, px = 256, gutter = 8, n = px + 2 * gutter;
  const atlas = [];
  for (let tx = 0; tx < 6; tx++) for (const ty of [-1, 0]) {
    const img = Buffer.alloc(n * n * 4);
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const x = tx * E + ((c + 0.5 - gutter) / px) * E, y = ty * E + ((r + 0.5 - gutter) / px) * E;
      const rgb = recorded(groundAlbedo(x, y), x, y, 0, light);
      img.set([...rgb.map((v) => Math.round(v * 255)), Math.abs(y) < 5.6 ? 255 : 0], (r * n + c) * 4);
    }
    const id = `${tx}_${ty}`;
    await sharp(img, { raw: { width: n, height: n, channels: 4 } }).webp({ lossless: true }).toFile(path.join(dir, `ground/tiles/${id}.webp`));
    atlas.push({ id, bounds: [tx * E, ty * E, (tx + 1) * E, (ty + 1) * E], pixels: px, gutter, texelSize: E / px, texture: `tiles/${id}.webp`, grid: { rows: 2, cols: 2, z: [0, 0, 0, 0] } });
  }
  json("ground/ground.json", { format: "reality-ground", version: 1, tiles: atlas });

  if (capture !== light) return;
  const sw = 512, sh = 256, sky = Buffer.alloc(sw * sh * 3);
  for (let y = 0; y < sh; y++) {
    const up = Math.max(0, 1 - y / (sh / 2));
    const c: RGB = light === "day" ? [0.82 - 0.2 * up, 0.85 - 0.16 * up, 0.88 - 0.1 * up] : [0.1 - 0.07 * up, 0.1 - 0.065 * up, 0.13 - 0.07 * up];
    for (let x = 0; x < sw; x++) sky.set(c.map((v) => Math.round(v * 255)), (y * sw + x) * 3);
  }
  await sharp(sky, { raw: { width: sw, height: sh, channels: 3 } }).png().toFile(path.join(dir, "sky.png"));
}

// ---------------------------------------------------------------- renders

type Build = "before" | "after";
type View = "scene" | "car";
type Toggle = "off" | "on";
const BUILDS: Build[] = ["before", "after"], VIEWS: View[] = ["scene", "car"], TOGGLES: Toggle[] = ["off", "on"];
/** the car view repeats the same paths with the car in frame; the panorama scenes cover it */
const viewsOf = (c: Capture) => (c === lightOf(c) ? VIEWS : VIEWS.slice(0, 1));
const shotId = (l: Capture, v: View, t: Toggle, b: Build) => `${l}-${v}-toggle-${t}-${b}`;

async function render() {
  // one step a second: software rendering takes about 10 s a step, and three steps bring the eased toggle in fully
  const FPS = 1;
  const shots = CAPTURES.flatMap((l) => viewsOf(l).flatMap((v) => TOGGLES.flatMap((t) => BUILDS.map((b) => ({
    id: shotId(l, v, t, b),
    build: b === "before" ? BASE : "head",
    scene: `synthetic-${l}`,
    t0: T, t1: T + 1 / FPS, fps: FPS, preroll: 3,
    size: [W, H], hud: ["off"],
    params: { mode: "live", vehicles: "clean", colour: "natural", ...(v === "scene" ? { bare: "1" } : { ribbon: "0" }), ...(t === "on" ? { night: "1" } : {}) },
    description: "SYNTHETIC scene, night toggle check",
  })))));
  const port = 8100 + Math.floor(Math.random() * 800);
  const server = spawn("bun", [path.join(REPO, "deploy/serve.ts"), SCENES, SCENES, String(port)], { stdio: "ignore" });
  const capture = async (list: typeof shots, name: string) => {
    const spec = path.join(OUT, name);
    writeFileSync(spec, JSON.stringify(list, null, 1));
    const p = spawn("bun", [path.join(HERE, "capture.ts"), spec, "--out", FRAMES, "--force"], {
      stdio: "inherit",
      env: { ...process.env, RS_STUDIO: `http://127.0.0.1:${port}`, RS_ENCODER: "png" },
    });
    const code = await new Promise((res) => p.on("close", res));
    if (code !== 0) throw new Error(`capture exited ${code}`);
  };
  try {
    await capture(shots, "shots.json");
    // software rendering now and then runs into the capture tool's time limit: draw those shots once more
    const late = new Set(await unsettled());
    if (late.size) await capture(shots.filter((s) => late.has(s.id)), "shots-retry.json");
  } finally {
    server.kill();
  }
}

/** shots whose frame was grabbed before everything for it was in */
async function unsettled() {
  const manifest = JSON.parse(await Bun.file(path.join(FRAMES, "manifest.json")).text()) as { shots: { id: string; unsettled_frames: number }[] };
  return manifest.shots.filter((s) => s.unsettled_frames).map((s) => s.id);
}

type Img = { data: Buffer; file: string };
async function frame(id: string): Promise<Img> {
  const dir = path.join(FRAMES, `${id}.mp4.part.mp4.png`);
  const [first] = readdirSync(dir).sort();
  if (!first) throw new Error(`${id}: no frame`);
  const file = path.join(dir, first);
  return { data: await sharp(file).removeAlpha().raw().toBuffer(), file };
}

// ---------------------------------------------------------------- measurements

/** fixed image regions of the chase view, as fractions [x0, y0, x1, y1] */
const REGIONS: Record<string, [number, number, number, number]> = {
  "road (atlas)": [0.35, 0.5, 0.65, 0.95],
  "roadside (splats)": [0.0, 0.62, 0.12, 0.95],
  "facades (splats)": [0.02, 0.3, 0.25, 0.5],
  sky: [0.3, 0.02, 0.7, 0.18],
};
/** the car in the car view */
const CAR: [number, number, number, number] = [0.45, 0.53, 0.55, 0.7];
/** the lamps move the car's pixels by up to 16 when toggled; trim that lost its night fill, by about 50 */
const CAR_TOGGLE_MAX = 30;
/** mean luminance, 0..255 display code values */
function luma(img: Img, [x0, y0, x1, y1]: [number, number, number, number]) {
  let s = 0, n = 0;
  for (let y = Math.round(y0 * H); y < Math.round(y1 * H); y++) for (let x = Math.round(x0 * W); x < Math.round(x1 * W); x++) {
    const i = (y * W + x) * 3;
    s += 0.2126 * img.data[i] + 0.7152 * img.data[i + 1] + 0.0722 * img.data[i + 2];
    n++;
  }
  return s / n;
}
/** over the whole frame, or only inside or outside the car's box */
function difference(a: Img, b: Img, part: "all" | "car" | "around car" = "all") {
  let max = 0, sum = 0, n = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const inCar = x >= CAR[0] * W && x < CAR[2] * W && y >= CAR[1] * H && y < CAR[3] * H;
    if (part !== "all" && inCar !== (part === "car")) continue;
    for (let i = (y * W + x) * 3, end = i + 3; i < end; i++) {
      const d = Math.abs(a.data[i] - b.data[i]);
      max = Math.max(max, d);
      sum += d;
      n++;
    }
  }
  return { max, mean: +(sum / n).toFixed(4) };
}

async function sheet(light: Capture, view: View) {
  const cells = await Promise.all(TOGGLES.flatMap((t, row) => BUILDS.map(async (b, col) => ({ input: (await frame(shotId(light, view, t, b))).file, left: col * W, top: 60 + row * (H + 44), t, b }))));
  const h = 60 + 2 * (H + 44);
  const text = cells.map((c) => `<text x="${c.left + 16}" y="${c.top + H + 31}">night toggle ${c.t.toUpperCase()}, ${c.b} (${c.b === "before" ? BASE : "this change"})</text>`).join("");
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${2 * W}" height="${h}" font-family="sans-serif" font-size="24" fill="#fff"><text x="16" y="40" font-weight="bold">SYNTHETIC scene, ${lightOf(light) === "night" ? "recorded at night" : "recorded by day"}${light.endsWith("-nosky") ? ", no sky panorama" : ""} (not real footage)</text>${text}</svg>`;
  await sharp({ create: { width: 2 * W, height: h, channels: 3, background: "#1c1c1c" } })
    .composite([...cells.map(({ input, left, top }) => ({ input, left, top })), { input: Buffer.from(svg), left: 0, top: 0 }])
    .png()
    .toFile(path.join(OUT, `synthetic-${light}-${view}.png`));
}

async function main() {
  rmSync(OUT, { recursive: true, force: true });
  mkdirSync(FRAMES, { recursive: true });
  for (const l of CAPTURES) await writeScene(l);
  await render();

  const kept = {} as Record<Capture, Record<Build, Record<string, { off: number; on: number; kept: number }>>>;
  const changed: Record<string, { max: number; mean: number }> = {};
  for (const l of CAPTURES) {
    kept[l] = {} as (typeof kept)[Capture];
    for (const b of BUILDS) {
      const [off, on] = await Promise.all(TOGGLES.map((t) => frame(shotId(l, "scene", t, b))));
      kept[l][b] = Object.fromEntries(Object.entries(REGIONS).map(([k, r]) => {
        const x = luma(off, r), y = luma(on, r);
        return [k, { off: +x.toFixed(1), on: +y.toFixed(1), kept: +(y / x).toFixed(3) }];
      }));
    }
    for (const v of viewsOf(l)) {
      for (const t of TOGGLES) {
        const [a, b] = await Promise.all(BUILDS.map((b) => frame(shotId(l, v, t, b))));
        // older builds can leave the car's trim black on a night recording, when its model loads late
        const around = l === "night" && v === "car" && t === "off";
        changed[`${l} ${v} toggle ${t}${around ? ", around the car" : ""}`] = difference(a, b, around ? "around car" : "all");
      }
      await sheet(l, v);
    }
  }
  const failures: string[] = [];
  const [carOff, carOn] = await Promise.all(TOGGLES.map((t) => frame(shotId("night", "car", t, "after"))));
  const car = difference(carOff, carOn, "car");
  if (car.max > CAR_TOGGLE_MAX) failures.push(`night recording, car: the toggle changes it by up to ${car.max}/255, its trim lost the night fill`);
  for (const l of ["night", "night-nosky"] as const) for (const [k, v] of Object.entries(kept[l].after)) if (v.kept < 0.95 || v.kept > 1.05) failures.push(`${l} recording, ${k}: the toggle changes brightness to ${v.kept} of the recording`);
  if (kept["night-nosky"].after.sky.off > 40) failures.push(`night-nosky recording: sky luminance ${kept["night-nosky"].after.sky.off} with the toggle off`);
  for (const [k, v] of Object.entries(changed)) if (!/^night-nosky |^night .* on$/.test(k) && v.max > 0) failures.push(`${k}: differs from ${BASE} by up to ${v.max}/255`);
  for (const id of await unsettled()) failures.push(`${id}: the frame did not settle`);

  writeFileSync(path.join(OUT, "metrics.json"), JSON.stringify({ synthetic: true, base: BASE, size: [W, H], T, luminance: kept, before_after_difference: changed, night_car_toggle_difference: car, failures }, null, 1));
  for (const l of CAPTURES) for (const b of BUILDS) {
    console.log(`\n${l} recording, ${b}: mean luminance toggle off -> on (share kept)`);
    for (const [k, v] of Object.entries(kept[l][b])) console.log(`  ${k.padEnd(20)} ${v.off} -> ${v.on} (${v.kept})`);
  }
  console.log("\nbefore against after, per channel (0..255)");
  for (const [k, v] of Object.entries(changed)) console.log(`  ${k.padEnd(24)} max ${v.max}, mean ${v.mean}`);
  console.log(`\nnight recording, after: the toggle changes the car by up to ${car.max}`);
  console.log(failures.length ? `\nFAIL\n  ${failures.join("\n  ")}` : "\nPASS");
  process.exit(failures.length ? 1 : 0);
}

await main();
