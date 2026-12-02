'use strict';
const $ = id => document.getElementById(id);
const el = (tag, value) => {
  const node = document.createElement(tag);
  if (value != null) node.textContent = value;
  return node;
};
const finite = Number.isFinite;
const number = (v, digits = 2) => finite(v) ?
    v.toLocaleString('zh-CN', {maximumFractionDigits: digits}) :
    '—';
const clock = t =>
    Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2, '0');
const stamp = t => finite(t) ?
    new Date(t * 1000).toLocaleString('zh-CN', {hour12: false}) :
    '未收到';
const validPoint = p => p && finite(p.x) && finite(p.y);
const facts = pairs => {
  const list = el('dl');
  for (const [name, value] of pairs) {
    const row = el('div');
    row.append(el('dt', name), el('dd', value ?? '—'));
    list.append(row);
  }
  return list;
};
let data = {};
let loadError = '';
let page = 'map';
const linkedMode = new URLSearchParams(window.location.search).get('mode');
let explicitMode = linkedMode === 'live' || linkedMode === 'replay';
let mode = explicitMode ? linkedMode : 'replay';

let time = 0;
let playing = false;
let frameId = 0;
let lastFrame = 0;

let live = {};
let selectedRobotKey = null;
let rosterSignature = '';
const robotKey = robot => JSON.stringify([robot.fleet, robot.name]);
const experimentNames = new Map([
  ['greedy_live', '贪心调度（原发布设置）'],
  ['greedy_matched_live', '贪心调度'],
  ['round_robin_matched_live', '轮询调度'],
  ['ppo_validated_live', '默认机场 PPO'],
  ['full_ppo_matched_live', '完整 PPO']
]);
let pollTimer;
let liveVersion = 0;

let view = null;
let zoom = 1;
let panX = 0;
let panY = 0;
let drag = null;
const canvas = $('map'), ctx = canvas.getContext('2d');
const record = () => data.replay || {};
const samples = () => record().samples || [];
const duration = () => Number(record().duration) || 0;
const robots = () => Array.isArray(live.robots) ? live.robots : [];
function stale(t, snapshot = live) {
  if (!finite(t) || !finite(snapshot.serverTime)) return true;
  const elapsed = (performance.now() - snapshot.receivedAt) / 1000;
  return snapshot.serverTime + elapsed - t > 15;
}
function stop() {
  playing = false;
  cancelAnimationFrame(frameId);
  $('play').textContent = '▶ 播放';
}
function progress() {
  $('timeline').value = time;
  $('timer').textContent = clock(time) + ' / ' + clock(duration());
  draw();
}
function tick(now) {
  if (!playing) return;
  time = Math.min(
      duration(), time + (now - lastFrame) / 1000 * Number($('speed').value));
  lastFrame = now;
  progress();
  if (time >= duration())
    stop();
  else
    frameId = requestAnimationFrame(tick);
}
$('play').onclick = () => {
  if (playing) {
    stop();
    return;
  }
  if (time >= duration()) time = 0;
  playing = true;
  lastFrame = performance.now();
  $('play').textContent = 'Ⅱ 暂停';
  frameId = requestAnimationFrame(tick);
};
$('timeline').oninput = () => {
  stop();
  time = Number($('timeline').value);
  progress();
};
function activeIndex(points) {
  let low = 0, high = points.length;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (points[mid].t <= time)
      low = mid + 1;
    else
      high = mid;
  }
  return Math.max(0, low - 1);
}
function draw() {
  if (page !== 'map') return;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const ratio = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * ratio) ||
      canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const map = data.map || {}, vertices = map.vertices || [],
        walls = map.walls || [], snap = samples();
  const points = vertices.filter(validPoint)
                     .concat(
                         mode === 'replay' ? snap.filter(validPoint) :
                                             robots().filter(validPoint));
  for (const wall of walls) {
    if (wall.length === 4)
      points.push({x: wall[0], y: wall[1]}, {x: wall[2], y: wall[3]});
  }
  if (!points.length) return;
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const p of points)
    if (validPoint(p)) {
      xmin = Math.min(xmin, p.x);
      xmax = Math.max(xmax, p.x);
      ymin = Math.min(ymin, p.y);
      ymax = Math.max(ymax, p.y);
    }
  const scale = Math.min(
                    (w - 52) / Math.max(1, xmax - xmin),
                    (h - 76) / Math.max(1, ymax - ymin)) *
      zoom;
  view =
      {cx: (xmin + xmax) / 2, cy: (ymin + ymax) / 2, base: scale / zoom, w, h};
  const px = x => w / 2 + panX + (x - (xmin + xmax) / 2) * scale;
  const py = y => h / 2 + panY - (y - (ymin + ymax) / 2) * scale;
  function path(p) {
    ctx.lineTo(px(p.x), py(p.y));
  }
  function segment(x1, y1, x2, y2) {
    ctx.moveTo(px(x1), py(y1));
    ctx.lineTo(px(x2), py(y2));
  }
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (const wall of walls) segment(...wall);
  ctx.strokeStyle = '#728477';
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.beginPath();
  for (const [a, b] of map.lanes || [])
    if (validPoint(vertices[a]) && validPoint(vertices[b])) {
      segment(vertices[a].x, vertices[a].y, vertices[b].x, vertices[b].y);
    }
  ctx.strokeStyle = '#82a492';
  ctx.lineWidth = 1.3;
  ctx.stroke();
  ctx.fillStyle = '#698e78';
  for (const p of vertices)
    if (validPoint(p)) {
      ctx.beginPath();
      ctx.arc(px(p.x), py(p.y), 1.8, 0, Math.PI * 2);
      ctx.fill();
    }
  const distance = Math.pow(10, Math.floor(Math.log10(70 / scale)));
  const length = distance *
      (70 / scale / distance >= 5     ? 5 :
           70 / scale / distance >= 2 ? 2 :
                                        1);
  const right = w - 15, baseY = h - 14;
  ctx.strokeStyle = '#5d7463';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(right - length * scale, baseY - 4);
  ctx.lineTo(right - length * scale, baseY);
  ctx.lineTo(right, baseY);
  ctx.lineTo(right, baseY - 4);
  ctx.stroke();
  ctx.font = '10px Consolas, monospace';
  ctx.fillStyle = '#395b48';
  ctx.textAlign = 'right';
  ctx.fillText(number(length) + ' m', right, baseY - 6);
  ctx.textAlign = 'left';
  // Keep landmark labels clear of controls, task markers and one another.
  const occupied = [
    [0, 0, 42, 55], [w - 57, 0, w, h < 350 ? 204 : 170], [0, h - 44, 175, h],
    [w - 90, h - 32, w, h]
  ];
  if (mode === 'replay' && snap.length) {
    const p = snap[activeIndex(snap)];
    occupied.push([px(p.x) - 12, py(p.y) - 32, px(p.x) + 95, py(p.y) + 12]);
  }
  const named = vertices.filter(p => p.name && validPoint(p));
  const landmarks =
      named.filter(p => zoom > 2 || /^(?:n|s)\d+$|^zone_\d+$/.test(p.name));
  ctx.font = '11px Consolas, monospace';
  for (const p of landmarks) {
    const x = px(p.x) + 5, y = py(p.y) - 5;
    const box = [x - 3, y - 12, x + ctx.measureText(p.name).width + 3, y + 4];
    if (box[0] < 4 || box[2] > w - 4 || box[1] < 4 || box[3] > h - 4) continue;
    if (occupied.some(
            ([a, b, c, d]) =>
                box[0] < c && box[2] > a && box[1] < d && box[3] > b))
      continue;
    occupied.push([box[0] - 11, box[1] - 7, box[2] + 11, box[3] + 7]);
    ctx.strokeStyle = '#edefe4';
    ctx.lineWidth = 3;
    ctx.strokeText(p.name, x, y);
    ctx.fillStyle = '#516b5b';
    ctx.fillText(p.name, x, y);
  }
  function marker(p, color, caption, radius = 6) {
    if (!validPoint(p)) return;
    const x = px(p.x), y = py(p.y);
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = '#fffdf3';
    ctx.lineWidth = 2;
    ctx.stroke();
    if (caption) {
      ctx.font = 'bold 12px "Microsoft YaHei", sans-serif';
      const bw = ctx.measureText(caption).width + 12;
      const left = Math.min(w - bw - 3, Math.max(3, x + 9));
      ctx.fillStyle = '#fffdf1ed';
      ctx.fillRect(left, y - 24, bw, 20);
      ctx.fillStyle = '#284638';
      ctx.fillText(caption, left + 6, y - 10);
    }
  }
  if (mode === 'replay' && snap.length) {
    ctx.beginPath();
    snap.forEach(path);
    ctx.strokeStyle = '#cf7959';
    ctx.lineWidth = 3;
    ctx.stroke();
    const idx = activeIndex(snap);
    ctx.beginPath();
    snap.slice(0, idx + 1).forEach(path);
    ctx.lineWidth = 4;
    ctx.strokeStyle = '#b94c27';
    ctx.stroke();
    marker(record().goalPosition, '#8a592e', '');
    marker(snap[idx], '#b54c2c', record().robot);
  } else if (mode === 'live' && live.connected) {
    const active = robots().filter(r => r.level === 'L1' && !stale(r.updatedAt ?? live.updatedAt));
    for (const robot of active) {
      if (robotKey(robot) !== selectedRobotKey) marker(robot, '#587b69', '', 4);
    }
    const selected = active.find(r => robotKey(r) === selectedRobotKey);
    if (selected) marker(selected, '#b54c2c', selected.name, 7);
  }
}
function setZoom(factor, x = 0, y = 0) {
  const next = Math.max(.6, Math.min(32, zoom * factor)), ratio = next / zoom;
  panX = x + (panX - x) * ratio;
  panY = y + (panY - y) * ratio;
  zoom = next;
  draw();
}
$('zoomIn').onclick = () => setZoom(1.55);
$('zoomOut').onclick = () => setZoom(1 / 1.55);
function focusTask(fraction) {
  if (!view || !samples().length) return;
  const positions = samples().filter(validPoint);
  if (!positions.length) return;
  const xs = positions.map(p => p.x), ys = positions.map(p => p.y);
  const left = Math.min(...xs), right = Math.max(...xs),
        bottom = Math.min(...ys), top = Math.max(...ys);
  zoom = Math.max(
      .6,
      Math.min(
          32, view.w * fraction / Math.max(1, right - left) / view.base,
          view.h * fraction / Math.max(1, top - bottom) / view.base));
  panX = (view.cx - (left + right) / 2) * zoom * view.base;
  panY = ((bottom + top) / 2 - view.cy) * zoom * view.base;
  draw();
}
$('focus').onclick = () => focusTask(.55);
function reset() {
  zoom = 1;
  panX = 0;
  panY = 0;
  draw();
}
$('reset').onclick = reset;
canvas.onwheel = e => {
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  setZoom(
      e.deltaY < 0 ? 1.2 : 1 / 1.2, e.clientX - rect.left - rect.width / 2,
      e.clientY - rect.top - rect.height / 2);
};
canvas.onpointerdown = e => {
  drag = [e.clientX, e.clientY];
  canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove = e => {
  if (!drag) return;
  panX += e.clientX - drag[0];
  panY += e.clientY - drag[1];
  drag = [e.clientX, e.clientY];
  draw();
};
canvas.onpointerup = canvas.onpointercancel = () => {
  drag = null;
};
new ResizeObserver(draw).observe(canvas);
function renderReplay() {
  const r = record(), snap = samples(), box = $('details');
  box.replaceChildren();
  $('detailTitle').textContent = '任务记录';
  $('mapMessage').textContent =
      loadError || (!snap.length ? '暂无回放采样' : '');
  if (!snap.length) {
    box.append(el('p', loadError || '暂无可用任务记录。'));
    return;
  }
  const route = el('div');
  route.className = 'route';
  for (const [label, value] of [['出发点', r.start], ['目的地', r.goal]]) {
    const row = el('div');
    row.append(el('small', label), el('strong', value ?? '—'));
    route.append(row);
  }
  box.append(
      route, facts([
        ['执行机器人', r.robot], ['所属车队', r.fleet],
        ['任务编号', r.requestId],
        ['车队到站确认', r.arrivalConfirmed === true ? '已确认' : '暂无确认'],
        ['采样时长', number(duration(), 1) + ' s'],
        ['末帧距终点', number(r.arrivalErrorM, 3) + ' m']
      ]));
}
function updateRobotPicker(roster) {
  const picker = $('robotSelect');
  let selected = roster.find(robot => robotKey(robot) === selectedRobotKey);
  if (!selected) {
    selected =
        roster.find(
            robot => /delivery|配送/i.test(robot.fleet + ' ' + robot.name)) ||
        roster[0];
  }
  selectedRobotKey = selected ? robotKey(selected) : null;
  const signature = JSON.stringify(roster.map(robotKey));
  if (rosterSignature !== signature) {
    picker.replaceChildren();
    for (const robot of roster) {
      const option = el('option', robot.name + ' · ' + robot.fleet);
      option.value = robotKey(robot);
      picker.append(option);
    }
    rosterSignature = signature;
  }
  picker.value = selectedRobotKey ?? '';
  $('fleetPicker').hidden = !selected;
  const fleets = new Set(roster.map(robot => robot.fleet));
  $('fleetSummary').textContent =
      roster.length + ' 台机器人 · ' + fleets.size + ' 支车队';
  return selected;
}
$('robotSelect').onchange = event => {
  selectedRobotKey = event.target.value;
  renderLive();
};
function renderLive() {
  $('detailTitle').textContent = '机器人状态';
  const box = $('details');
  box.replaceChildren();
  const status = live.error && !live.connected ? '实时连接异常' :
      live.enabled === false                   ? '实时接口未启用' :
      live.enabled === undefined               ? '正在连接实时接口' :
      !live.connected ? (live.updatedAt ? '实时连接中断' : '等待首条车队数据') :
      !robots().length      ? '等待机器人数据' :
      stale(live.updatedAt) ? '数据已超时' :
                              '已连接';
  $('mapMessage').textContent = status === '已连接' ? loadError : status;
  $('liveBar').textContent = status + '　·　上次接收 ' + stamp(live.updatedAt);
  const experiment = live.experiment;
  const progressLine = $('liveExperiment');
  progressLine.hidden = !experiment;
  if (experiment) {
    const pieces = [];
    if (experiment.algorithm) pieces.push(experimentNames.get(experiment.algorithm) || experiment.algorithm);
    if (finite(experiment.completed) && finite(experiment.total))
      pieces.push(
          '本轮已完成 ' + experiment.completed + ' / ' + experiment.total);
    if (finite(experiment.elapsed))
      pieces.push('仿真耗时 ' + number(experiment.elapsed, 1) + ' 秒');
    if (finite(experiment.distance))
      pieces.push('三车总里程 ' + number(experiment.distance, 1) + ' 米');
    if (finite(experiment.updatedAt))
      pieces.push('记录时间 ' + stamp(experiment.updatedAt));
    progressLine.textContent = pieces.join(' · ');
    progressLine.hidden = !pieces.length;
  }
  const r = updateRobotPicker(robots());
  if (!r)
    box.append(el('p', live.error || status));
  else {
    box.append(facts([
      ['车队', r.fleet],
      [
        '状态',
        !live.connected || stale(r.updatedAt ?? live.updatedAt) ? '信号中断' :
                                                                  r.mode
      ],
      ['楼层', r.level], ['最近坐标', number(r.x) + ', ' + number(r.y)],
      ['接收时间', stamp(r.updatedAt ?? live.updatedAt)]
    ]));
  }
  draw();
}
async function readLive() {
  const res = await fetch('/api/live', {
    cache: 'no-store', signal: AbortSignal.timeout(6500)
  });
  if (!res.ok) throw Error();
  // HTTP Date and receipt timestamps come from the same server clock.
  const receivedAt = performance.now();
  const serverTime = Date.parse(res.headers.get('Date')) / 1000;
  return {...await res.json(), receivedAt, serverTime};
}

async function detectFleet() {
  try {
    const snapshot = await readLive();
    if (explicitMode || !snapshot.enabled || !snapshot.connected || stale(snapshot.updatedAt, snapshot)) return;
    if (!Array.isArray(snapshot.robots) || !snapshot.robots.some(
        robot => validPoint(robot) && !stale(robot.updatedAt ?? snapshot.updatedAt, snapshot))) return;
    live = snapshot;
    switchMode('live');
  } catch {
    // An offline dashboard opens on the recorded navigation task.
  }
}

async function poll(version) {
  try {
    const body = await readLive();
    if (version !== liveVersion) return;
    live = body;
  } catch {
    if (version !== liveVersion) return;
    live = {...live, connected: false, error: '无法读取实时接口'};
  }
  renderLive();
  pollTimer = setTimeout(() => poll(version), 2500);
}
function refreshMode() {
  clearTimeout(pollTimer);
  liveVersion++;
  const isReplay = mode === 'replay';
  $('replayMode').setAttribute('aria-pressed', isReplay);
  $('liveMode').setAttribute('aria-pressed', !isReplay);
  if (isReplay) {
    $('liveExperiment').hidden = true;
    $('fleetPicker').hidden = true;
  }
  $('focus').hidden = !isReplay || !samples().length;
  $('player').hidden = !isReplay;
  $('liveBar').hidden = isReplay;
  $('routeLegend').hidden = !isReplay;
  $('mapTag').textContent = isReplay ? '任务回放' : '实时数据';
  $('introText').textContent = isReplay ?
      '查看机场导航路网与任务回放轨迹。' :
      '查看只读接口接收的机器人位置与状态。';
  if (page === 'map' && !isReplay) {
    renderLive();
    poll(liveVersion);
  } else if (isReplay)
    renderReplay();
  draw();
}
function switchMode(next, manual = false) {
  if (manual) explicitMode = true;
  if (mode === next) return;
  stop();
  mode = next;
  reset();
  refreshMode();
}
$('replayMode').onclick = () => switchMode('replay', true);
$('liveMode').onclick = () => switchMode('live', true);
function switchPage(next) {
  if (next !== 'exp') stopRun();
  stop();
  page = next;
  const map = page === 'map';
  $('mapPage').hidden = !map;
  $('expPage').hidden = map;
  for (const [tab, active] of [[$('tabMap'), map], [$('tabExp'), !map]]) {
    if (active)
      tab.setAttribute('aria-current', 'page');
    else
      tab.removeAttribute('aria-current');
  }
  refreshMode();
}
$('tabMap').onclick = () => switchPage('map');
$('tabExp').onclick = () => switchPage('exp');

const runFile = /^\/data\/runs\/[a-z][a-z0-9-]*\.csv$/;
let runSamples = [];
let runIndex = 0;
let runFrame = 0;
let runRequest = 0;
let runChoices = [];

function readRunCsv(csv) {
  // The telemetry exporter writes single-line numeric and text fields.
  const lines = csv.replace(/^\uFEFF/, '').trim().split(/\r?\n/);
  function cells(line) {
    return Array.from((line + ',').matchAll(/(?:"((?:[^"]|"")*)"|([^",]*)),/g),
                      match => (match[1] ?? match[2]).replace(/""/g, '"').trim());
  }
  const headers = cells(lines.shift());
  const columns = ['total_experiment_time', 'total_tasks', 'completed_tasks', 'total_movement_distance']
      .map(name => headers.indexOf(name));
  if (columns.includes(-1)) throw Error('CSV 缺少时间、任务数或里程列。');
  const points = [];
  for (const line of lines) {
    if (!line.trim()) continue;
    const row = cells(line);
    const values = columns.map(i => row[i] ? Number(row[i]) : NaN);
    const [time, released, completed, distance] = values;
    const previous = points[points.length - 1];
    if (!values.every(finite) || time < 0 || distance < 0 ||
        !Number.isInteger(released) || !Number.isInteger(completed) ||
        completed < 0 || released > 8 || completed > released ||
        (previous && (time < previous.time || released < previous.released || completed < previous.completed))) {
      throw Error('CSV 包含无效采样。');
    }
    points.push({time, released, completed, distance});
    if (released === 8 && completed === 8) return points;
  }
  throw Error('CSV 尚无完整的 8/8 采样。');
}

function stopRun() {
  cancelAnimationFrame(runFrame);
  runFrame = 0;
  $('runPlay').textContent = '▶ 播放';
}

function chartX(point) {
  const first = runSamples[0].time;
  const span = runSamples[runSamples.length - 1].time - first;
  return span ? 1000 * (point.time - first) / span : 0;
}

function selectSample(index) {
  runIndex = index;
  const p = runSamples[index];
  $('sampleSeek').value = index;
  $('sampleSeek').setAttribute('aria-valuetext', number(p.time) + ' 仿真秒');
  $('runTime').textContent = number(p.time) + ' 秒';
  $('runReleased').textContent = p.released + ' / 8';
  $('runCompleted').textContent = p.completed + ' / 8';
  $('runDistance').textContent = number(p.distance) + ' m';
  for (const attr of ['x1', 'x2']) $('sampleCursor').setAttribute(attr, chartX(p));
}

async function loadRun() {
  stopRun();
  const request = ++runRequest;
  const run = runChoices[Number($('runChoice').value)];
  runSamples = [];
  $('runPlayback').hidden = true;
  $('runRetry').hidden = true;
  $('runLoad').textContent = '正在读取采样记录…';
  try {
    const response = await fetch(run.csv, {signal: AbortSignal.timeout(12000)});
    if (!response.ok) throw Error('无法读取此轮 CSV。');
    const points = readRunCsv(await response.text());
    if (request !== runRequest) return;
    runSamples = points;
    const first = points[0], last = points[points.length - 1];
    for (const key of ['released', 'completed']) {
      let path = 'M0 ' + (99 - first[key] * 12.25);
      for (const point of points.slice(1)) path += ' H' + chartX(point) + ' V' + (99 - point[key] * 12.25);
      $(key + 'Path').setAttribute('d', path);
    }
    $('runFirst').textContent = number(first.time) + ' 仿真秒';
    $('runLast').textContent = number(last.time) + ' 仿真秒';
    $('sampleSeek').max = points.length - 1;
    selectSample(0);
    $('runPlayback').hidden = false;
    $('runLoad').textContent = '';
  } catch (error) {
    if (request !== runRequest) return;
    $('runLoad').textContent = error.message.startsWith('CSV') ? error.message : '无法读取此轮 CSV，请重试。';
    $('runRetry').hidden = false;
  }
}

$('runChoice').onchange = $('runRetry').onclick = loadRun;
$('sampleSeek').oninput = event => { stopRun(); selectSample(Number(event.target.value)); };
$('runPlay').onclick = () => {
  if (runFrame) { stopRun(); return; }
  if (!runSamples.length) return;
  if (runIndex === runSamples.length - 1) selectSample(0);
  const start = performance.now(), initialTime = runSamples[runIndex].time;
  $('runPlay').textContent = 'Ⅱ 暂停';
  function advance(now) {
    const target = initialTime + (now - start) * .01;
    let index = runIndex;
    while (index + 1 < runSamples.length && runSamples[index + 1].time <= target) index++;
    if (index !== runIndex) selectSample(index);
    if (index === runSamples.length - 1) stopRun();
    else runFrame = requestAnimationFrame(advance);
  }
  runFrame = requestAnimationFrame(advance);
};

function prepareRunReplay(runs) {
  runChoices = runs.filter(run => run.status !== 'observed' && run.completed === 8 && run.total === 8 && runFile.test(run.csv));
  $('progressPanel').hidden = !runChoices.length;
  const menu = $('runChoice');
  menu.replaceChildren();
  runChoices.forEach((run, i) => {
    const option = el('option', run.label);
    option.value = i;
    menu.append(option);
  });
  if (runChoices.length) loadRun();
}

function renderRuns() {
  const runs = Array.isArray(data.runs) ? data.runs : [];
  prepareRunReplay(runs);
  const box = $('runs');
  box.replaceChildren();
  $('runsPanel').hidden = !runs.length;
  for (const run of runs) {
    const row = el('section');
    row.className = 'run-record';
    const observed = run.status === 'observed';
    row.append(el('h3', observed ? run.label + ' · 观察截止' : run.label), facts([
      [observed ? '已完成 / 已发布' : '已完成任务', number(run.completed, 0) + ' / ' + number(run.total, 0)],
      [observed ? '截至末次采样的观察时长（仿真秒）' : '总用时（仿真秒）', number(run.elapsedSimSeconds)],
      ['三车合计里程（米）', number(run.totalDistanceMeters)],
      ['任务发布跨度（仿真秒）', observed && run.releaseWindowSeconds == null ? '尚未发布全部八项' : number(run.releaseWindowSeconds)],
      ['物理仿真步长（毫秒）', number(run.physicsStepMs, 3)]
    ]));
    if (run.note) row.append(el('p', run.note));
    if (runFile.test(run.csv)) {
      const download = el('a', '下载此轮 CSV');
      download.href = run.csv;
      download.download = '';
      download.className = 'run-download';
      row.append(download);
    }
    box.append(row);
  }
}

function renderExperiments() {
  renderRuns();
  const box = $('bench'), rows = data.benchmarks || [];
  box.replaceChildren();
  if (!rows.length)
    box.append(el('p', loadError || '暂无历史评估结果。'));
  else {
    box.append(el('p', '八项任务总完成时间（秒，按轮取平均）'));
    const chart = el('div');
    chart.className = 'chart';
    const max = Math.max(1, ...rows.map(r => finite(r.time) ? r.time : 0));
    for (const row of rows) {
      const line = el('div'), track = el('div'), bar = el('div');
      line.className = 'barrow';
      track.className = 'track';
      bar.className = 'bar';
      bar.style.width = Math.max(0, (row.time || 0) / max * 100) + '%';
      track.append(bar);
      line.append(el('span', row.name), track, el('strong', number(row.time)));
      chart.append(line);
    }
    const wrap = el('div'), table = el('table'),
          head = table.createTHead().insertRow();
    wrap.className = 'tablewrap';
    table.setAttribute('aria-label', '历史调度指标');
    for (const title
             of ['策略', '耗时标准差 (s)', '任务数方差', '等待 (s)',
                 '单车平均里程 (m)'])
      head.append(el('th', title));
    const body = table.createTBody();
    for (const r of rows) {
      const tr = body.insertRow();
      for (const v
               of [r.name,
                   ...[r.sd, r.variance, r.wait, r.distance].map(
                       x => number(x))])
        tr.append(el('td', v));
    }
    wrap.append(table);
    box.append(
        chart, wrap, el('p', '任务数方差按三台车最终收到的完成回执数计算。'));
  }
  const t = data.training, training = $('training');
  training.replaceChildren();
  if (!t)
    training.append(el('p', loadError || '暂无新训练记录。'));
  else {
    training.append(facts([
      [
        '快照状态',
        t.status === 'trained'         ? '训练完成' :
            t.status === 'in_progress' ? '训练中' :
                                         '未提供'
      ],
      ['训练环境', t.environment]
    ]));
    for (const v of t.variants || []) {
      const pairs = [['训练步数', number(v.steps, 0)], ['随机种子', v.seed]];
      if (v.host) pairs.push(['训练主机', v.host]);
      if (v.phase) pairs.push(['模型阶段', v.phase]);
      if (finite(v.completedEpisodes))
        pairs.push(['完成回合', number(v.completedEpisodes, 0)]);
      if (finite(v.evaluatedEpisodes))
        pairs.push(['评估回合', number(v.evaluatedEpisodes, 0)]);
      training.append(el('h3', v.label), facts(pairs));
      const archive = v.modelUrl;
      if (typeof archive === 'string' && /^\/models\/[a-z][a-z0-9-]*\.zip$/.test(archive)) {
        const link = el('a', '下载此模型权重（ZIP）');
        link.href = archive;
        link.download = '';
        link.className = 'run-download';
        link.setAttribute('aria-label', '下载' + v.label + '（' + v.phase + '）权重');
        training.append(link);
      }
    }
  }
  const arrival = $('arrival'), r = record();
  arrival.replaceChildren();
  if (samples().length)
    arrival.append(facts([
      ['车队到站确认', r.arrivalConfirmed === true ? '已确认' : '暂无确认'],
      ['到达目标', r.goal], ['末帧距终点', number(r.arrivalErrorM, 3) + ' m']
    ]));
  else
    arrival.append(el('p', loadError || '暂无到站记录。'));
}
async function boot() {
  try {
    const res = await fetch('/data/mission.json', {cache: 'no-store'});
    if (!res.ok) throw Error();
    data = await res.json();
  } catch {
    loadError = '任务数据载入失败，请刷新重试。';
  }
  const canPlay = duration() > 0 && samples().length > 1;
  $('play').disabled = !canPlay;
  $('timeline').disabled = !canPlay;
  $('timeline').max = duration();
  $('source').textContent = data.sourceCommit ?
      '底层基线 ' + String(data.sourceCommit).slice(0, 10) :
      '';
  renderExperiments();
  refreshMode();
  progress();
  if (mode === 'replay' && window.matchMedia('(max-width: 550px)').matches) {
    focusTask(.23);
  }
  if (!explicitMode) detectFleet();
}
boot();
