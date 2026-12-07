"use strict";

const data = window.OPENING_ROUTES;
const $ = selector => document.querySelector(selector);
const canvas = $("#map");
const ctx = canvas.getContext("2d");
const width = canvas.width;
const height = canvas.height;
const { origin, cell, size, terrain, places } = data.map;
const teams = { falcons: "Falcons", "100-thieves": "100 Thieves" };
const colors = { ct: "#6debf1", t: "#ffc083" };
const reasons = { elimination: "清场", bomb_defused: "拆包", bomb_exploded: "炸弹引爆", time_ran_out: "时间耗尽" };
const callouts = {
  BombsiteA: "A 包点", BombsiteB: "B 包点", CTSpawn: "CT 出生区", TSpawn: "T 出生区",
  Middle: "中路", TopofMid: "中路上口", Apartments: "B 二楼", TRamp: "A 一楼",
  SnipersNest: "窗口", Catwalk: "B 小", Connector: "拱门", Underpass: "下水道",
  PalaceInterior: "A 二楼",
};
const names = {
  ak47: "AK-47", awp: "AWP", m4a4: "M4A4", m4a1s: "M4A1-S", mp9: "MP9", mac10: "MAC-10",
  galilar: "加利尔", famas: "法玛斯", ssg08: "鸟狙", xm1014: "连喷", mag7: "MAG-7",
  glock18: "格洛克", usps: "USP-S", deserteagle: "沙鹰", p250: "P250", dualberettas: "双枪",
  tec9: "Tec-9", fiveseven: "FN57", p90: "P90", ump45: "UMP-45", hkp2000: "P2000",
};
const heights = new Map();
const surfaces = new Map();
const outline = new Map();
for (const [row, from, length, z] of terrain) {
  for (let col = from; col < from + length; col += 1) heights.set(row * size[0] + col, z);
  if (!surfaces.has(z)) surfaces.set(z, new Path2D());
  surfaces.get(z).rect(origin[0] + from * cell, origin[1] + row * cell, length * cell + 1, cell + 1);
}
for (const [row, from, length, z] of terrain) {
  if (!outline.has(z)) outline.set(z, new Path2D());
  const border = outline.get(z);
  for (let col = from; col < from + length; col += 1) {
    const x = origin[0] + col * cell;
    const y = origin[1] + row * cell;
    if (row === 0 || !heights.has((row - 1) * size[0] + col)) {
      border.moveTo(x, y);
      border.lineTo(x + cell, y);
    }
    if (col === 0 || !heights.has(row * size[0] + col - 1)) {
      border.moveTo(x, y);
      border.lineTo(x, y + cell);
    }
    if (!heights.has((row + 1) * size[0] + col)) {
      border.moveTo(x, y + cell);
      border.lineTo(x + cell, y + cell);
    }
    if (col + 1 === size[0] || !heights.has(row * size[0] + col + 1)) {
      border.moveTo(x + cell, y);
      border.lineTo(x + cell, y + cell);
    }
  }
}

const elevations = [...surfaces.keys()].sort((a, b) => a - b);
const background = ctx.createLinearGradient(0, 0, width, height);
background.addColorStop(0, "#32302b");
background.addColorStop(1, "#101419");
const bounds = [
  origin[0] + (size[0] * cell) / 2,
  origin[1] + (size[1] * cell) / 2,
];
let round = data.rounds.find(item => item.number === 13) ?? data.rounds[0];
let mode = "compare";
let seconds = 0;
let selected = round.players.findIndex(player => player.name === "NiKo");
let follow = true;
let contextual = true;
let frame = null;
let lastUpdate = 0;

function heightAt(x, y) {
  const col = Math.floor((x - origin[0]) / cell);
  const row = Math.floor((y - origin[1]) / cell);
  if (col < 0 || row < 0 || col >= size[0] || row >= size[1]) return -168;
  return (heights.get(row * size[0] + col) ?? -7) * 24;
}

function overlayTransform(camera, z = -168) {
  const { x, y, scale: k } = camera;
  return [k, k * 0.18, k * 0.17, -k * 0.79,
          width / 2 - k * (x + .17 * y), height * 0.51 - k * (.18 * x - .79 * y + .44 * (z + 168))];
}

function project(camera, point) {
  const [x, y] = point;
  const [a, b, c, d, e, f] = overlayTransform(camera, heightAt(x, y));
  return [a * x + c * y + e, b * x + d * y + f];
}

function pointAt(path, time, hz) {
  const index = Math.min(path.length - 1, time * hz);
  const lower = Math.floor(index);
  const upper = Math.min(path.length - 1, lower + 1);
  const weight = index - lower;
  const a = path[lower];
  const b = path[upper];
  return [a[0] + (b[0] - a[0]) * weight, a[1] + (b[1] - a[1]) * weight, a[2] ?? 1];
}

function forecasts(slot) {
  if (!contextual || !round.previous) return round.openingOnly[slot];
  return round.candidates[slot][0].path;
}

function cameraView() {
  if (!follow) return { x: bounds[0] - 50, y: bounds[1] - 50, scale: .237 };
  const path = mode === "forecast" ? forecasts(selected)
    : mode === "previous" ? round.previous.route[selected] : round.actual[selected];
  const hz = mode === "forecast" ? 1 : data.sampleHz;
  const cameraSeconds = Math.max(0, seconds - .32);
  const center = pointAt(path, cameraSeconds, hz);
  const ahead = pointAt(path, Math.min(data.seconds, cameraSeconds + 1.15), hz);
  return { x: center[0] * .64 + ahead[0] * .36,
           y: center[1] * .64 + ahead[1] * .36, scale: .57 };
}

function drawMap(camera) {
  ctx.fillStyle = background;
  ctx.fillRect(0, 0, width, height);
  for (const z of elevations) {
    ctx.setTransform(...overlayTransform(camera, z * 24 - 72));
    ctx.fillStyle = "#14191b";
    ctx.fill(surfaces.get(z));
  }
  for (const z of elevations) {
    ctx.setTransform(...overlayTransform(camera, z * 24));
    const lightness = Math.max(28, Math.min(46, 37 + (z + 7) * 1.3));
    ctx.fillStyle = `hsl(35 16% ${lightness}%)`;
    ctx.fill(surfaces.get(z));
    ctx.strokeStyle = "#c9b39276";
    ctx.lineWidth = 3;
    ctx.stroke(outline.get(z));
  }
  ctx.resetTransform();

  for (const [key, point] of Object.entries(places)) {
    if (!["BombsiteA", "BombsiteB", "CTSpawn", "TSpawn", "Middle", "SnipersNest", "Apartments"].includes(key)) continue;
    const important = key === "BombsiteA" || key === "BombsiteB";
    const [x, y] = project(camera, point);
    if (x < 38 || x > width - 38 || y < 44 || y > height - 33) continue;
    ctx.font = `650 ${important ? 22 : 15}px system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.strokeStyle = "#252522cc";
    ctx.lineWidth = 4;
    ctx.strokeText(callouts[key], x, y);
    ctx.fillStyle = important ? "#e5c294" : "#e2d9c7";
    ctx.fillText(callouts[key], x, y);
  }
  ctx.textAlign = "left";
}

function trace(camera, points, maxTime, hz, color, options) {
  const { alpha, stroke, dashed, glow } = options;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = stroke;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  if (dashed) ctx.setLineDash([12, 9]);
  if (glow) {
    ctx.shadowColor = color;
    ctx.shadowBlur = 14;
  }
  ctx.beginPath();
  const first = project(camera, points[0]);
  ctx.moveTo(...first);
  for (let i = 1; i <= Math.min(points.length - 1, Math.floor(maxTime * hz)); i += 1) {
    if (points[i][2] === 0) break;
    ctx.lineTo(...project(camera, points[i]));
  }
  ctx.lineTo(...project(camera, pointAt(points, maxTime, hz)));
  ctx.stroke();
  ctx.restore();
}

function marker(camera, path, hz, time, side, isFocus, text) {
  const position = pointAt(path, time, hz);
  if (!position[2]) return;
  const [x, y] = project(camera, position);
  const after = project(camera, pointAt(path, Math.min(data.seconds, time + .18), hz));
  const before = project(camera, pointAt(path, Math.max(0, time - .18), hz));
  const heading = Math.atan2(after[1] - before[1], after[0] - before[0]);
  const color = colors[side];
  ctx.save();
  ctx.translate(x, y);
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.globalAlpha = isFocus ? 1 : .84;
  ctx.lineWidth = isFocus ? 3 : 2;
  ctx.beginPath();
  ctx.arc(0, 0, isFocus ? 14 : 8, 0, Math.PI * 2);
  if (isFocus) {
    ctx.shadowColor = color;
    ctx.shadowBlur = 15;
    ctx.stroke();
    ctx.shadowBlur = 0;
  } else ctx.stroke();
  ctx.rotate(heading);
  ctx.beginPath();
  ctx.moveTo(isFocus ? 10 : 6, 0);
  ctx.lineTo(-4, 4);
  ctx.lineTo(-4, -4);
  ctx.closePath();
  ctx.fill();
  ctx.restore();

  if (isFocus) {
    ctx.font = "700 20px system-ui, sans-serif";
    ctx.lineWidth = 4;
    ctx.strokeStyle = "#111719";
    ctx.strokeText(text, x + 17, y - 15);
    ctx.fillStyle = "#fff";
    ctx.fillText(text, x + 17, y - 15);
  }
}

function render() {
  const camera = cameraView();
  drawMap(camera);
  const previous = mode === "previous";
  const time = mode === "forecast" ? data.seconds : seconds;
  const drawOrder = round.players.map((_, slot) => slot).filter(slot => slot !== selected);
  drawOrder.push(selected);
  for (const slot of drawOrder) {
    const player = round.players[slot];
    const side = previous ? round.previous.players[slot].side : player.side;
    const color = colors[side];
    const focusPlayer = selected === slot;
    if (!previous) {
      if (mode === "forecast" && focusPlayer && contextual && round.previous) {
        round.candidates[slot].forEach((option, index) => {
          if (index !== 0) trace(camera, option.path, data.seconds, 1, color,
                                       {alpha: .26, stroke: 3, dashed: true});
        });
      }
      trace(camera, forecasts(slot), data.seconds, 1, color,
            {alpha: focusPlayer ? .84 : .19, stroke: focusPlayer ? 5 : 2, dashed: true, glow: focusPlayer});
    }
    if (mode !== "forecast") {
      const actual = previous ? round.previous.route[slot] : round.actual[slot];
      trace(camera, actual, time, data.sampleHz, color,
            {alpha: focusPlayer ? 1 : .48, stroke: focusPlayer ? 7 : 3.5, glow: focusPlayer});
      marker(camera, actual, data.sampleHz, time, side, focusPlayer, player.name);
    } else {
      marker(camera, forecasts(slot), 1, 0, side, focusPlayer, player.name);
    }
  }
  const clockValue = seconds.toFixed(1).padStart(4, "0");
  $("#clock").textContent = `+${clockValue} s`;
  $("#timeline").value = seconds;
}

function element(tag, text, className) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (className) el.className = className;
  return el;
}

function refreshRoster() {
  const rosters = $("#rosters");
  rosters.replaceChildren();
  for (const [slug, name] of Object.entries(teams)) {
    const picks = round.players.map((player, index) => ({...player, index})).filter(p => p.team === slug);
    const side = mode === "previous" ? round.previous.players[picks[0].index].side : picks[0].side;
    const box = element("div", "", "roster");
    const heading = element("h2", name);
    heading.append(element("span", side.toUpperCase(), `badge ${side}`));
    const buttons = element("div", "", "buttons");
    picks.forEach(player => {
      const button = element("button", player.name);
      button.type = "button";
      button.setAttribute("aria-pressed", String(player.index === selected));
      button.addEventListener("click", () => {
        selected = player.index;
        refreshPanel();
        render();
      });
      buttons.append(button);
    });
    box.append(heading, buttons);
    rosters.append(box);
  }
}

function nearestCallout(path) {
  const end = path[path.length - 1];
  return Object.entries(places).reduce((best, [key, point]) => {
    const distance = Math.hypot(end[0] - point[0], end[1] - point[1]);
    return distance < best[1] ? [key, distance] : best;
  }, ["Middle", Infinity])[0];
}

function refreshPanel() {
  const player = round.players[selected];
  const previous = round.previous;
  const focus = $("#focus");
  refreshRoster();
  focus.replaceChildren(element("strong", player.name));
  const guns = player.items.map(item => names[item]).filter(Boolean);
  const gear = [...new Set(guns)].join("／") || "开局装备";
  focus.append(element("p", `${gear} · 估算 $${player.equip.toLocaleString("en-US")} 装备值`));
  const [spawnX, spawnY] = round.start[selected];
  focus.append(element("p", `${player.side.toUpperCase()} 出生坐标 ${Math.round(spawnX)}, ${Math.round(spawnY)}`));
  if (contextual && previous) {
    const list = element("ol", "");
    round.candidates[selected].forEach((option, index) => {
      const row = element("li", "");
      row.append(element("span", `${index === 0 ? "主路线" : "备选"} · ${callouts[nearestCallout(option.path)]}附近`),
                 element("span", `${option.weight.toFixed(1)}%`));
      list.append(row);
    });
    focus.append(list, element("p", "权重用于排列路线。"));
  } else {
    focus.append(element("p", `主路线 · ${callouts[nearestCallout(forecasts(selected))]}附近`));
  }

  $("#previous").textContent = previous
    ? `第 ${previous.number} 回合 · ${teams[previous.winner]} 赢 · ${reasons[previous.reason]}${previous.switch ? " · 本回合换边" : ""}。${player.name} ${previous.players[selected].kills} 杀，${previous.players[selected].survived ? "存活" : "阵亡"}。`
    : "本场首回合。";
  $("#inputs").textContent = `${player.side.toUpperCase()} 出生位、面向、双方出生阵形、装备和比分。${contextual && previous ? "加入上一局的走位和结果。" : ""}`;
}

function refreshControls() {
  const previous = mode === "previous";
  const shown = previous ? round.previous : round;
  const sideGroup = previous ? shown.players : round.players;
  $("#falcons-score").textContent = shown.score[0];
  $("#thieves-score").textContent = shown.score[1];
  $("#falcons-side").className = sideGroup[0].side;
  $("#thieves-side").className = sideGroup[5].side;
  $("#mode-label").textContent = {previous: "上回合 · 实战", forecast: "冻结结束 · 预测", compare: "本回合 · 对照"}[mode];
  $("#legend").innerHTML = {
    previous: '<span><i></i>上回合实线</span>',
    forecast: '<span><i class="dashed"></i>开局候选路线</span>',
    compare: '<span><i class="dashed"></i>预测</span><span><i></i>实际走位</span>',
  }[mode];
  $("#camera").setAttribute("aria-pressed", String(follow));
  $("#camera").textContent = follow ? "切换全图" : "恢复跟拍";
  for (const button of $("#modes").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.value === mode));
    button.disabled = button.value === "previous" && !round.previous;
  }
  $("#use-context").disabled = !round.previous;
  $("#use-context").checked = contextual && Boolean(round.previous);
  $("#play").disabled = mode === "forecast";
  $("#timeline").disabled = mode === "forecast";
}

function stop() {
  if (frame !== null) cancelAnimationFrame(frame);
  frame = null;
  $("#play").textContent = "播放";
}

function step(now) {
  if (lastUpdate !== 0) seconds = Math.min(data.seconds, seconds + (now - lastUpdate) / 1000);
  lastUpdate = now;
  render();
  if (seconds < data.seconds) frame = requestAnimationFrame(step);
  else stop();
}

function reset() {
  stop();
  seconds = 0;
  refreshControls();
  refreshPanel();
  render();
}

for (const item of data.rounds) {
  const option = element("option", String(item.number).padStart(2, "0"));
  option.value = item.number;
  option.selected = item.number === round.number;
  $("#round").append(option);
}
$("#round").addEventListener("change", event => {
  const name = round.players[selected].name;
  round = data.rounds.find(item => item.number === Number(event.target.value));
  selected = round.players.findIndex(player => player.name === name);
  if (selected < 0) selected = 0;
  if (!round.previous && mode === "previous") mode = "compare";
  reset();
});
$("#modes").addEventListener("click", event => {
  const button = event.target.closest("button");
  if (!button || button.disabled) return;
  mode = button.value;
  reset();
});
$("#camera").addEventListener("click", () => {
  follow = !follow;
  refreshControls();
  render();
});
$("#use-context").addEventListener("change", event => {
  contextual = event.target.checked;
  refreshPanel();
  render();
});
$("#timeline").addEventListener("input", () => {
  stop();
  seconds = Number($("#timeline").value);
  render();
});
$("#play").addEventListener("click", () => {
  if (frame !== null) {
    stop();
    return;
  }
  if (seconds >= data.seconds) seconds = 0;
  lastUpdate = 0;
  $("#play").textContent = "暂停";
  frame = requestAnimationFrame(step);
});

const modelMetrics = data.metrics;
$("#benchmark").textContent = `同一张 Mirage 的 ${data.benchmarkRounds} 个回合 · 1–10 秒平均位置误差 ${modelMetrics.current.ade} → ${modelMetrics.full.ade} 游戏单位（加入上一回合）`;
reset();
