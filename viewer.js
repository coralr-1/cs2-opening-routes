"use strict";

const catalog = window.ROUTES_CATALOG;
window.OPENING_MAPS = {};
window.OPENING_REPLAYS = {};
const $ = selector => document.querySelector(selector);
const canvas = $("#map");
const ctx = canvas.getContext("2d");
const width = canvas.width;
const height = canvas.height;
const colors = { ct: "#6debf1", t: "#ffc083" };
const reasons = { elimination: "清场", bomb_defused: "拆包", bomb_exploded: "炸弹引爆", time_ran_out: "时间耗尽" };
const names = { "natus-vincere": "NAVI", "100-thieves": "100 Thieves", "the-mongolz": "The MongolZ",
                "mouz": "MOUZ", "g2": "G2", "nip": "NIP", "fut": "FUT", "furia": "FURIA", "faze": "FaZe", "betboom": "BetBoom" };
const callouts = { BombsiteA: "A 包点", BombsiteB: "B 包点", CTSpawn: "CT 出生区", TSpawn: "T 出生区",
                   Middle: "中路", TopofMid: "中路上口", Apartments: "二楼", TRamp: "A 坡",
                   SnipersNest: "窗口", Catwalk: "小道", Connector: "拱门", Underpass: "下水道",
                   PalaceAlley: "A 二楼外", PalaceInterior: "A 二楼", SideAlley: "匪口侧道" };
const requests = new Map();
const textures = new Map();
let mapKey;
let summary;
let opening;
let round;
let selected = 0;
let mode = "forecast";
let seconds = 0;
let follow = false;
let lower = false;
let contextual = true;
let frame = null;
let lastUpdate = 0;
let loading = true;
let revision = 0;

function script(path) {
  if (!requests.has(path)) {
    requests.set(path, new Promise((ok, fail) => {
      const tag = document.createElement("script");
      tag.src = `maps/${path}.js?v=3`;
      tag.onload = ok;
      tag.onerror = () => {
        requests.delete(path);
        tag.remove();
        fail(new Error("地图数据加载失败"));
      };
      document.head.append(tag);
    }));
  }
  return requests.get(path);
}

function picture(url) {
  if (!textures.has(url)) {
    const image = new Image();
    image.crossOrigin = "anonymous";
    image.addEventListener("load", () => { if (!loading) render(); });
    image.src = url;
    textures.set(url, image);
  }
  return textures.get(url);
}

function at(path, time) {
  const index = Math.min(path.length - 1, time);
  const a = path[Math.floor(index)];
  const b = path[Math.min(path.length - 1, Math.ceil(index))];
  const fraction = index - Math.floor(index);
  return [a[0] + (b[0] - a[0]) * fraction, a[1] + (b[1] - a[1]) * fraction, a[2] ?? 1];
}

function forecast(slot) {
  return contextual && round.previous ? round.candidates[slot][0].path : round.openingOnly[slot];
}

function activePath(slot) {
  if (mode === "compare") return window.OPENING_REPLAYS[mapKey][round.number][slot];
  if (mode === "previous") return round.previous.route[slot];
  return forecast(slot);
}

function view() {
  const [[minX, minY], [maxX, maxY]] = opening.bounds;
  const path = activePath(selected);
  if (!follow || !path.length) {
    return { x: (minX + maxX) / 2, y: (minY + maxY) / 2,
             scale: Math.min((width - 100) / (maxX - minX), (height - 105) / (maxY - minY)) };
  }
  const pos = at(path, Math.max(0, seconds - .25));
  const lead = at(path, Math.min(catalog.seconds, seconds + .8));
  return {x: pos[0] * .7 + lead[0] * .3, y: pos[1] * .7 + lead[1] * .3, scale: .54};
}

function screen(camera, x, y) {
  return [width / 2 + (x - camera.x) * camera.scale,
          height / 2 - (y - camera.y) * camera.scale];
}

function paintRadar(camera) {
  const { radar } = summary;
  ctx.fillStyle = "#141a20";
  ctx.fillRect(0, 0, width, height);
  const image = picture(lower && radar.lower ? radar.lower : radar.image);
  if (image.complete && image.naturalWidth) {
    const length = 1024 * radar.scale * camera.scale;
    ctx.filter = "brightness(1.12) contrast(1.06)";
    ctx.drawImage(image, ...screen(camera, ...radar.origin), length, length * image.naturalHeight / image.naturalWidth);
    ctx.filter = "none";
    canvas.dataset.radar = lower ? "lower" : "native";
  } else {
    const mesh = opening.fallback;
    const length = mesh.cell * camera.scale;
    ctx.fillStyle = "#303f4b";
    for (const [x, y] of mesh.points) {
      ctx.fillRect(...screen(camera, mesh.origin[0] + x * mesh.cell, mesh.origin[1] + (y + 1) * mesh.cell),
                   length + .5, length + .5);
    }
    canvas.dataset.radar = "fallback";
  }
  const labels = Object.entries(radar.layout).filter(([key]) => !lower || key.startsWith("bomb"));
  const labelKeys = { bombA: "BombsiteA", bombB: "BombsiteB", CTSpawn: "CTSpawn", TSpawn: "TSpawn" };
  ctx.font = "700 20px system-ui, sans-serif";
  ctx.textAlign = "center";
  for (const [key, fraction] of labels) {
    const px = radar.origin[0] + fraction[0] * 1024 * radar.scale;
    const py = radar.origin[1] - fraction[1] * 1024 * radar.scale;
    const [x, y] = screen(camera, px, py);
    if (x < 45 || x > width - 45 || y < 44 || y > height - 33) continue;
    ctx.lineWidth = 5;
    ctx.strokeStyle = "#10171b";
    ctx.strokeText(callouts[labelKeys[key]], x, y - 10);
    ctx.fillStyle = key.startsWith("bomb") ? "#ffd299" : "#c2d7e5";
    ctx.fillText(callouts[labelKeys[key]], x, y - 10);
  }
  ctx.textAlign = "left";
}

function trace(camera, path, through, color, options) {
  if (!path.length) return;
  const { fade, stroke, dashed, glow } = options;
  ctx.save();
  ctx.globalAlpha = fade;
  ctx.strokeStyle = color;
  ctx.lineWidth = stroke;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  if (dashed) ctx.setLineDash([12, 8]);
  if (glow) {
    ctx.shadowColor = color;
    ctx.shadowBlur = 12;
  }
  ctx.beginPath();
  ctx.moveTo(...screen(camera, ...path[0]));
  for (let i = 1; i <= Math.min(path.length - 1, Math.floor(through)); i += 1) {
    if (path[i][2] === 0) break;
    ctx.lineTo(...screen(camera, ...path[i]));
  }
  ctx.lineTo(...screen(camera, ...at(path, through)));
  ctx.stroke();
  ctx.restore();
}

function playerMarker(camera, path, time, side, focus, name) {
  if (!path.length) return;
  const point = at(path, time);
  if (!point[2]) return;
  const [x, y] = screen(camera, ...point);
  const before = screen(camera, ...at(path, Math.max(0, time - .12)));
  const after = screen(camera, ...at(path, Math.min(catalog.seconds, time + .18)));
  const angle = Math.atan2(after[1] - before[1], after[0] - before[0]);
  ctx.save();
  ctx.translate(x, y);
  ctx.strokeStyle = colors[side];
  ctx.fillStyle = colors[side];
  ctx.lineWidth = focus ? 3 : 2;
  ctx.globalAlpha = focus ? 1 : .72;
  ctx.beginPath();
  ctx.arc(0, 0, focus ? 12 : 7, 0, Math.PI * 2);
  ctx.stroke();
  ctx.rotate(angle);
  ctx.beginPath();
  ctx.moveTo(focus ? 8 : 5, 0);
  ctx.lineTo(-4, 4);
  ctx.lineTo(-4, -4);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
  if (focus) {
    ctx.font = "700 20px system-ui, sans-serif";
    ctx.lineWidth = 5;
    ctx.strokeStyle = "#12171c";
    ctx.strokeText(name, x + 17, y - 10);
    ctx.fillStyle = "#fff";
    ctx.fillText(name, x + 17, y - 10);
  }
}

function render() {
  const camera = view();
  paintRadar(camera);
  const order = round.players.map((_, slot) => slot).filter(slot => slot !== selected);
  order.push(selected);
  for (const slot of order) {
    const player = round.players[slot];
    const side = mode === "previous" ? round.previous.players[slot].side : player.side;
    const color = colors[side];
    const focus = slot === selected;
    if (mode !== "previous") {
      if (mode === "forecast" && focus && contextual && round.previous) {
        round.candidates[slot].slice(1).forEach(option => trace(camera, option.path, catalog.seconds, color,
                                                              {fade: .30, stroke: 3, dashed: true}));
      }
      trace(camera, forecast(slot), catalog.seconds, color,
            {fade: focus ? .87 : follow ? .16 : .44, stroke: focus ? 5 : 2.5, dashed: true, glow: focus});
    }
    const path = activePath(slot);
    if (mode !== "forecast") {
      trace(camera, path, seconds, color, {fade: focus ? 1 : .50, stroke: focus ? 6.5 : 3.5, glow: focus});
    }
    playerMarker(camera, path, seconds, side, focus, player.name);
  }
  $("#clock").textContent = `+${seconds.toFixed(1).padStart(4, "0")} s`;
  $("#timeline").value = seconds;
}

function el(tag, value, className) {
  const result = document.createElement(tag);
  result.textContent = value;
  if (className) result.className = className;
  return result;
}

function teamName(index) {
  if (index < 0) return "胜方缺失";
  const slug = opening.teams[index];
  return names[slug] ?? (slug ? slug.split("-").map(word => word[0].toUpperCase() + word.slice(1)).join(" ")
                           : `战队 ${index + 1}`);
}

function panels() {
  const rosters = $("#rosters");
  rosters.replaceChildren();
  [0, 1].forEach(team => {
    const options = round.players.map((player, index) => ({...player, index})).filter(p => p.team === team);
    const side = mode === "previous" ? round.previous.players[options[0].index].side : options[0].side;
    const roster = el("div", "", "roster");
    const header = el("h2", teamName(team));
    header.append(el("span", side.toUpperCase(), `badge ${side}`));
    const buttons = el("div", "", "buttons");
    for (const option of options) {
      const button = el("button", option.name);
      button.type = "button";
      button.setAttribute("aria-pressed", String(selected === option.index));
      button.addEventListener("click", () => {
        selected = option.index;
        panels();
        render();
      });
      buttons.append(button);
    }
    roster.append(header, buttons);
    rosters.append(roster);
  });

  const player = round.players[selected];
  const [x, y] = round.start[selected];
  const focus = $("#focus");
  focus.replaceChildren(el("strong", player.name),
    el("p", `${player.side.toUpperCase()} 出生坐标 ${Math.round(x)}, ${Math.round(y)}`),
    el("p", `装备值 $${player.equip.toLocaleString("en-US")} · 护甲 ${player.armor}${player.helmet ? " · 头盔" : ""}`));
  if (contextual && round.previous) {
    const list = el("ol", "");
    round.candidates[selected].forEach((option, i) => {
      const end = option.path.at(-1);
      const near = Object.entries(opening.labels).reduce((best, [key, pos]) => {
        const d = Math.hypot(end[0] - pos[0], end[1] - pos[1]);
        return d < best[1] ? [key, d] : best;
      }, ["", Infinity])[0];
      const row = el("li", "");
      row.append(el("span", near ? (callouts[near] ?? near) : `候选路线 ${i + 1}`),
                 el("span", `${option.weight.toFixed(1)}%`));
      list.append(row);
    });
    focus.append(list, el("p", "权重用于排列候选路线。"));
  }
  const previous = round.previous;
  if (previous) {
    const playerStats = previous.players[selected];
    $("#previous").textContent = `第 ${previous.number} 回合 · ${teamName(previous.winner)} 赢 · ${reasons[previous.reason] ?? previous.reason}。${player.name} ${playerStats.kills} 杀，${playerStats.survived ? "存活" : "阵亡"}。`;
  } else $("#previous").textContent = "该样本没有紧接的上一局记录。";
}

function controls() {
  const previous = mode === "previous";
  const source = previous ? round.previous : round;
  const sideGroup = previous ? source.players : round.players;
  $("#score1").textContent = source.score[0];
  $("#score2").textContent = source.score[1];
  $("#side1").className = sideGroup[0].side;
  $("#side2").className = sideGroup[5].side;
  $("#mode-label").textContent = {previous: "上回合实战", forecast: "冻结结束 · 预测", compare: "本回合实战对照"}[mode];
  $("#legend").innerHTML = {
    previous: '<span><i></i>上回合真实走位</span>',
    forecast: '<span><i class="dashed"></i>预测路线</span>',
    compare: '<span><i class="dashed"></i>预测</span><span><i></i>实战</span>',
  }[mode];
  if (summary.radar.lower) $("#legend").append(el("span", "轨迹按 XY 投影"));
  $("#camera").setAttribute("aria-pressed", String(follow));
  $("#camera").textContent = follow ? "切换全图" : "跟拍选手";
  $("#floor").hidden = !summary.radar.lower;
  $("#floor").setAttribute("aria-pressed", String(lower));
  $("#floor").textContent = lower ? "上层雷达" : "下层雷达";
  for (const button of $("#modes").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.value === mode));
    button.disabled = button.value === "previous" && !round.previous;
  }
  $("#use-context").disabled = !round.previous;
  $("#use-context").checked = contextual && Boolean(round.previous);
}

function stop() {
  if (frame !== null) cancelAnimationFrame(frame);
  frame = null;
  $("#play").textContent = "播放";
}

function step(now) {
  if (lastUpdate !== 0) seconds = Math.min(catalog.seconds, seconds + (now - lastUpdate) / 1000);
  lastUpdate = now;
  render();
  if (seconds < catalog.seconds) frame = requestAnimationFrame(step);
  else stop();
}

function reset() {
  stop();
  seconds = 0;
  controls();
  panels();
  render();
}

async function selectMap(key) {
  stop();
  loading = true;
  const request = ++revision;
  $("#benchmark").textContent = "正在加载地图";
  try {
    await script(`${key}-opening`);
    if (request !== revision) return;
    mapKey = key;
    summary = catalog.maps[key];
    opening = window.OPENING_MAPS[key];
    round = opening.rounds.find(item => item.number === 13 && item.previous) ?? opening.rounds[0];
    selected = 0;
    lower = false;
    mode = "forecast";
    $("#event").textContent = summary.event.toUpperCase();
    $("#team1").textContent = teamName(0);
    $("#team2").textContent = teamName(1);
    $("#fixture").href = `https://www.hltv.org/matches/${summary.hltv}/`;
    $("#round").replaceChildren(...opening.rounds.map(item => {
      const option = el("option", String(item.number).padStart(2, "0"));
      option.value = item.number;
      option.selected = item.number === round.number;
      return option;
    }));
    const audit = summary.metrics.with_previous;
    $("#benchmark").textContent = `${summary.name} · ${summary.metrics.rounds_with_history} 个保留回合平均位置误差 ${audit.current.ade} → ${audit.full.ade} 游戏单位（加入上一回合）`;
    loading = false;
    if (location.protocol !== "file:") {
      const url = new URL(location.href);
      url.searchParams.set("map", key);
      history.replaceState(null, "", url);
    }
    reset();
  } catch (error) {
    if (request === revision) $("#benchmark").textContent = error.message;
  }
}

$("#round").addEventListener("change", event => {
  if (loading) return;
  const name = round.players[selected].name;
  round = opening.rounds.find(item => item.number === Number(event.target.value));
  selected = Math.max(0, round.players.findIndex(player => player.name === name));
  if (!round.previous && mode === "previous") mode = "forecast";
  reset();
});
$("#modes").addEventListener("click", async event => {
  const button = event.target.closest("button");
  if (loading || !button || button.disabled) return;
  const request = ++revision;
  if (button.value === "compare") {
    try { await script(`${mapKey}-replay`); }
    catch (error) { $("#benchmark").textContent = error.message; return; }
  }
  if (request !== revision) return;
  mode = button.value;
  reset();
});
$("#camera").addEventListener("click", () => {
  if (loading) return;
  follow = !follow;
  controls();
  render();
});
$("#floor").addEventListener("click", () => {
  if (loading) return;
  lower = !lower;
  controls();
  render();
});
$("#use-context").addEventListener("change", event => {
  if (loading) return;
  contextual = event.target.checked;
  panels();
  render();
});
$("#timeline").addEventListener("input", () => {
  if (loading) return;
  stop();
  seconds = Number($("#timeline").value);
  render();
});
$("#play").addEventListener("click", () => {
  if (loading) return;
  if (frame !== null) { stop(); return; }
  if (seconds >= catalog.seconds) seconds = 0;
  lastUpdate = 0;
  $("#play").textContent = "暂停";
  frame = requestAnimationFrame(step);
});

const preferred = new URLSearchParams(location.search).get("map");
const key = Object.hasOwn(catalog.maps, preferred) ? preferred : "de_mirage";
$("#map-select").replaceChildren(...Object.entries(catalog.maps).map(([id, value]) => {
  const option = el("option", `${value.name} · ${value.chinese}`);
  option.value = id;
  option.selected = id === key;
  return option;
}));
$("#map-select").addEventListener("change", event => selectMap(event.target.value));
selectMap(key);
