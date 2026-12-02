/**
 * [INPUT] 真实 SVG 输出、MultiplaneStudio 本机源码和目标分组。
 * [OUTPUT] 每题的画片检查、三题动效所需的透明画片及采样点。
 * [POS] 使用工作台的生产 SVG 栅格器和关键帧采样器复核 MG 用途。
 * [PROTOCOL]: Update this header on change, then check AGENTS.md
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const [workbench, output] = process.argv.slice(2);
if (!workbench || !output) throw new Error('Usage: node check_workbench.mjs STUDIO_DIR EVIDENCE_DIR');
mkdirSync(output, { recursive: true });
const locate = path => pathToFileURL(resolve(workbench, path));
const { inspectVector, orderedGroups, plateSvg, raster } = await import(locate('core/svg-vector.js'));
const { sampleLayer } = await import(locate('engine/motion.js'));
const suite = dirname(fileURLToPath(import.meta.url));

const targets = {
  '01-logo-reveal': ['interlocking-rings', 'triangle-emblem', 'brand-name', 'brand-byline'],
  '02-kinetic-title': ['liang', 'yang', 'lighting-banner'],
  '03-animated-data': ['chart-bars', 'value-labels'],
  '04-path-flow': ['processing-flow', 'feedback-flow', 'trace-flow'],
  '05-gradient-sweep': ['gradient-banner', 'circular-emblem'],
  '06-glass-card-overlap': ['rear-panel', 'front-panel', 'translucent-vertical-band'],
  '07-stroke-write-on': ['spiral', 'foreground-trace'],
  '08-particle-grid': ['diamond-pattern', 'scattered-diamond'],
  '09-character-rig': ['outstretched-arms', 'bent-legs', 'handheld-ball'],
  '10-city-parallax': ['city-silhouette', 'foreground-road', 'rear-traffic-trails', 'stage-label'],
};
const demos = {
  '01-logo-reveal': {'interlocking-rings':0.1, 'triangle-emblem':0.4, 'brand-name':0.7, 'brand-byline':0.9},
  '03-animated-data': {'chart-bars':0.15, 'value-labels':0.65},
  '10-city-parallax': {'rear-traffic-trails':0.15, 'second-traffic-trail':0.32, 'first-traffic-trail':0.49,
    'front-traffic-trail':0.66, 'bottom-traffic-trail':0.82},
};
const checks = [];
for (const [name, groups] of Object.entries(targets)) {
  try {
    const scene = inspectVector(readFileSync(resolve(suite, 'results', name, 'output.svg'), 'utf8'));
    const full = raster(plateSvg(scene));
    const plates = orderedGroups(scene, groups).map(id => {
      const plate = raster(plateSvg(scene, id));
      if (plate.width !== full.width || plate.height !== full.height) throw new Error('Plate size mismatch');
      const pixels = plate.pixels;
      let opaqueOrTranslucent = 0;
      for (let i=3; i<pixels.length; i+=4) if (pixels[i] > 0) opaqueOrTranslucent++;
      if (!opaqueOrTranslucent) throw new Error(`Empty plate ${id}`);
      return {id, visible_pixels:opaqueOrTranslucent};
    });
    checks.push({name, accepted:true, warnings:scene.warnings, plates});
    if (!demos[name]) continue;
    writeFileSync(resolve(output, `${name}-full.png`), full.asPng());
    const topGroups = scene.groups.filter(group => !group.parent);
    const all = orderedGroups(scene, topGroups.map(group => group.id));
    const frames = [];
    for (const id of all) {
      const png = raster(plateSvg(scene, id)).asPng();
      writeFileSync(resolve(output, `${name}--${id}.png`), png);
      const start = demos[name][id];
      const layer = {opacity:start === undefined ? 1 : 0, x:0, keys:[]};
      if (start !== undefined) layer.keys.push({t:start,opacity:0},{t:start+0.48,opacity:1});
      const shift = name === '10-city-parallax' ? ({'city-silhouette':4, 'rear-building-silhouettes':9, 'open-city-towers':14}[id] ?? 0) : 0;
      if (shift) layer.keys.push({t:0.78,x:shift},{t:1.65,x:0});
      const samples = Array.from({length:36}, (_, i)=>sampleLayer(layer, i/16));
      frames.push({id, opacity:samples.map(frame=>frame.opacity), x:samples.map(frame=>frame.x)});
    }
    writeFileSync(resolve(output,`${name}-motion.json`), JSON.stringify(frames));
  } catch (error) {
    const prior = checks.find(check => check.name === name);
    if (prior) prior.demo_error = error.message;
    else checks.push({name, accepted:false, error:error.message});
  }
}
writeFileSync(resolve(output,'workbench-checks.json'), JSON.stringify(checks, null, 2)+'\n');
