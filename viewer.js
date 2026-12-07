"use strict";

const data = window.OPENING_ROUTES;
const canvas = document.querySelector("#map");
const ctx = canvas.getContext("2d");
const clock = document.querySelector("#clock");
const playerList = document.querySelector("#players");
const timeline = document.querySelector("#timeline");
const play = document.querySelector("#play");
const method = document.querySelector("#method");
const palette = { ct: "#72cdfd", t: "#ffba68" };
const { bounds, cell, tiles } = data.map;
const [minX, maxX, minY, maxY] = bounds;
const scale = Math.min((canvas.width - 80) / (maxX - minX), (canvas.height - 70) / (maxY - minY));
const marginX = (canvas.width - (maxX - minX) * scale) / 2;
const marginY = (canvas.height - (maxY - minY) * scale) / 2;
const point = (x, y) => [marginX + (x - minX) * scale, marginY + (maxY - y) * scale];
const background = document.createElement("canvas");
background.width = canvas.width;
background.height = canvas.height;
const mapContext = background.getContext("2d");

mapContext.fillStyle = "#0d141e";
mapContext.fillRect(0, 0, canvas.width, canvas.height);
mapContext.fillStyle = "#283747";
for (const [row, first, length] of tiles) {
  const corner = point(minX + first * cell, minY + (row + 1) * cell);
  mapContext.fillRect(...corner, length * cell * scale + 0.3, cell * scale + 0.3);
}
mapContext.fillStyle = "#9bafc3";
mapContext.font = "600 18px system-ui, sans-serif";
mapContext.textAlign = "center";
mapContext.fillText("A 包点", ...point(-530, -2009));
mapContext.fillText("B 包点", ...point(-2041, 291));
mapContext.fillText("中路", ...point(-631, -736));
mapContext.textAlign = "left";
mapContext.fillStyle = "#c8d8e9";
mapContext.font = "700 22px system-ui, sans-serif";
mapContext.fillText("MIRAGE", 32, canvas.height - 32);

let round = data.rounds[0];
let mode = "compare";
let seconds = 0;
let selected = null;
let frame = null;
let lastUpdate = 0;

function drawPath(coordinates, time, predicted, color, emphasize) {
  const lower = Math.floor(time);
  const upper = Math.min(data.seconds, lower + 1);
  const weight = time - lower;
  const [x0, y0] = coordinates[lower];
  const [x1, y1] = coordinates[upper];
  const end = point(x0 + (x1 - x0) * weight, y0 + (y1 - y0) * weight);

  ctx.globalAlpha = emphasize ? (predicted ? 0.78 : 1) : 0.15;
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = predicted ? 3 : 4;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.setLineDash(predicted ? [7, 7] : []);
  ctx.beginPath();
  ctx.moveTo(...point(...coordinates[0]));
  for (let second = 1; second <= lower; second += 1) {
    ctx.lineTo(...point(...coordinates[second]));
  }
  ctx.lineTo(...end);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(...end, predicted ? 5 : 6, 0, Math.PI * 2);
  if (predicted) {
    ctx.setLineDash([]);
    ctx.stroke();
  } else {
    ctx.fill();
  }
  ctx.globalAlpha = 1;
}

function render() {
  ctx.drawImage(background, 0, 0);
  for (const [index, player] of round.players.entries()) {
    const color = palette[player.side];
    const emphasize = selected === null || selected === index;
    if (mode !== "trace") {
      drawPath(round.prediction[index], data.seconds, true, color, emphasize);
    }
    if (mode !== "predict") {
      drawPath(round.actual[index], seconds, false, color, emphasize);
    }
  }
  if (selected !== null) {
    const player = round.players[selected];
    const route = mode === "predict" ? round.prediction : round.actual;
    const second = mode === "predict" ? data.seconds : Math.floor(seconds);
    const [x, y] = point(...route[selected][second]);
    ctx.font = "700 22px system-ui, sans-serif";
    ctx.fillStyle = palette[player.side];
    ctx.fillText(player.name, x + 12, y - 10);
  }
  clock.textContent = `+${seconds.toFixed(1)} s`;
  timeline.value = seconds;
}

function roster() {
  playerList.replaceChildren();
  for (const team of ["falcons", "100-thieves"]) {
    const players = round.players.filter(player => player.team === team);
    const heading = document.createElement("h2");
    heading.className = players[0].side;
    heading.textContent = `${team === "falcons" ? "Falcons" : "100 Thieves"} · ${players[0].side.toUpperCase()}`;
    const group = document.createElement("div");
    group.className = "roster";
    for (const player of players) {
      const index = round.players.indexOf(player);
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = player.name;
      button.setAttribute("aria-pressed", String(selected === index));
      button.addEventListener("click", () => {
        selected = selected === index ? null : index;
        playerList.querySelectorAll("button").forEach((choice, position) => {
          choice.setAttribute("aria-pressed", String(position === selected));
        });
        render();
      });
      group.append(button);
    }
    playerList.append(heading, group);
  }
  method.textContent = `本回合预测的 8 秒平均位置误差为 ${round.ade} 游戏单位。页面演示两轮手枪局。`;
}

function stop() {
  if (frame !== null) cancelAnimationFrame(frame);
  frame = null;
  play.textContent = "播放";
}

function step(now) {
  if (lastUpdate !== 0) seconds = Math.min(data.seconds, seconds + (now - lastUpdate) / 1000);
  lastUpdate = now;
  render();
  if (seconds < data.seconds) frame = requestAnimationFrame(step);
  else stop();
}

function controls(id, onChange) {
  const group = document.querySelector(id);
  group.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    group.querySelectorAll("button").forEach(choice => {
      choice.setAttribute("aria-pressed", String(choice === button));
    });
    onChange(button.value);
    render();
  });
}

controls("#rounds", value => {
  stop();
  round = data.rounds.find(item => item.number === Number(value));
  selected = null;
  seconds = 0;
  roster();
});
controls("#modes", value => {
  mode = value;
  if (mode === "predict") {
    stop();
    seconds = 0;
  }
  timeline.disabled = mode === "predict";
  play.disabled = mode === "predict";
});
timeline.addEventListener("input", () => {
  stop();
  seconds = Number(timeline.value);
  render();
});
play.addEventListener("click", () => {
  if (frame !== null) {
    stop();
    return;
  }
  if (seconds >= data.seconds) seconds = 0;
  lastUpdate = 0;
  play.textContent = "暂停";
  frame = requestAnimationFrame(step);
});
roster();
render();
