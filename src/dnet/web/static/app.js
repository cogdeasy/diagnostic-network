/* Diagnostic Network studio: author a spec against historical data, then validate it. */

const COLOURS = {
  faulted: '#e5534b',
  sensor: '#e3a008',
  healthy: '#55606f',
  accent: '#4da3ff',
  pass: '#2ea86a',
  text: '#e6edf3',
  muted: '#8b98a9',
  grid: 'rgba(138,152,169,.14)',
};

const PALETTE = ['#4da3ff', '#2ea86a', '#e3a008', '#c678dd', '#56b6c2', '#e5534b', '#d19a66'];

Chart.defaults.color = COLOURS.muted;
Chart.defaults.font.size = 11;
Chart.defaults.borderColor = COLOURS.grid;
Chart.defaults.animation = false;

const state = {
  specs: [],
  current: null,      // parsed spec summary from the last successful run
  yaml: '',
  baselineYaml: '',
  run: null,
  history: [],
  charts: {},
};

const $ = (id) => document.getElementById(id);
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? '–' : Number(v).toFixed(d));

/* ---------- YAML editing without a YAML library: line-targeted rewrites ---------- */

/* Replace `key: value` inside the block of the symptom named `symptomName`. */
function setSymptomField(yamlText, symptomName, key, value) {
  const lines = yamlText.split('\n');
  let inBlock = false;
  for (let i = 0; i < lines.length; i += 1) {
    const nameMatch = lines[i].match(/^\s*-\s*name:\s*(\S+)/);
    if (nameMatch) inBlock = nameMatch[1] === symptomName;
    if (!inBlock) continue;
    const re = new RegExp(`^(\\s*)${key}:\\s*.*$`);
    if (re.test(lines[i])) {
      lines[i] = lines[i].replace(re, `$1${key}: ${value}`);
      return lines.join('\n');
    }
  }
  return yamlText;
}

/* Replace a `key: value` line inside a named top-level block (diagnosis, acceptance). */
function setBlockField(yamlText, block, key, value) {
  const lines = yamlText.split('\n');
  let inBlock = false;
  for (let i = 0; i < lines.length; i += 1) {
    if (/^\S/.test(lines[i])) inBlock = lines[i].startsWith(`${block}:`);
    if (!inBlock) continue;
    const re = new RegExp(`^(\\s+)${key}:\\s*.*$`);
    if (re.test(lines[i])) {
      lines[i] = lines[i].replace(re, `$1${key}: ${value}`);
      return lines.join('\n');
    }
  }
  return yamlText;
}

/* ---------- rendering ---------- */

function renderSpecControls(spec) {
  $('spec-description').textContent = spec.description;

  const tunables = $('tunables');
  tunables.innerHTML = '';
  spec.symptoms.forEach((s) => {
    const span = Math.max(Math.abs(s.saturation), Math.abs(s.onset)) * 2 || 1;
    const row = document.createElement('div');
    row.className = 'tunable';
    row.innerHTML = `
      <span class="name">${s.name}${s.required ? ' <em>required</em>' : ''}
        <small>${s.feature}${s.units ? ` · ${s.units}` : ''}</small></span>
      <input type="range" min="${(-span / 4).toFixed(3)}" max="${span.toFixed(3)}"
             step="${(span / 200).toFixed(4)}" value="${s.onset}">
      <output>${s.onset}</output>`;
    const slider = row.querySelector('input');
    const out = row.querySelector('output');
    slider.addEventListener('input', () => {
      const value = Number(slider.value).toFixed(2);
      out.textContent = value;
      state.yaml = setSymptomField(state.yaml, s.name, 'onset', value);
      $('yaml').value = state.yaml;
      markDirty();
    });
    slider.addEventListener('change', () => run());
    tunables.appendChild(row);
  });

  const gates = $('gates-edit');
  gates.innerHTML = `
    <div class="tunable">
      <span class="name">confidence threshold<small>diagnosis</small></span>
      <input id="conf" type="range" min="0.05" max="0.95" step="0.01"
             value="${spec.diagnosis.confidence_threshold}">
      <output>${spec.diagnosis.confidence_threshold}</output>
    </div>
    <div class="tunable">
      <span class="name">min symptoms<small>diagnosis</small></span>
      <input id="minsym" type="range" min="1" max="${spec.symptoms.length}" step="1"
             value="${spec.diagnosis.min_symptoms}">
      <output>${spec.diagnosis.min_symptoms}</output>
    </div>`;
  const bind = (id, block, key, decimals) => {
    const el = $(id);
    const out = el.parentElement.querySelector('output');
    el.addEventListener('input', () => {
      const value = decimals ? Number(el.value).toFixed(decimals) : el.value;
      out.textContent = value;
      state.yaml = setBlockField(state.yaml, block, key, value);
      $('yaml').value = state.yaml;
      markDirty();
    });
    el.addEventListener('change', () => run());
  };
  bind('conf', 'diagnosis', 'confidence_threshold', 2);
  bind('minsym', 'diagnosis', 'min_symptoms', 0);
}

function markDirty() {
  $('gate').classList.add('dirty');
}

function renderGate(result) {
  const gate = $('gate');
  gate.classList.remove('dirty');
  gate.classList.toggle('pass', result.passed);
  gate.classList.toggle('fail', !result.passed);
  $('gate-status').textContent = result.passed ? 'PASS' : 'FAIL';
  $('gate-detail').textContent = result.passed
    ? 'Meets every acceptance criterion in the specification. This is what CI gates on.'
    : result.failures.join(' · ');
}

function metricCard(label, value, criterion, ok) {
  return `<div class="metric ${criterion ? (ok ? 'ok' : 'bad') : ''}">
    <div class="label">${label}</div>
    <div class="value">${value}</div>
    <div class="criterion ${criterion ? '' : 'neutral'}">${criterion || '&nbsp;'}</div>
  </div>`;
}

function renderMetrics(result) {
  const m = result.metrics;
  const c = result.criteria;
  const det = m.detection_rate;
  const fa = m.false_alarm_rate;
  const lead = m.median_lead_time_flights;
  $('metrics').innerHTML = [
    metricCard('detection rate', fmt(det, 3), `need ≥ ${c.min_detection_rate}`,
      det === null || det >= c.min_detection_rate),
    metricCard('false alarm rate', fmt(fa, 3), `need ≤ ${c.max_false_alarm_rate}`,
      fa === null || fa <= c.max_false_alarm_rate),
    metricCard('median lead time', `${fmt(lead, 1)}`, `need ≥ ${c.min_median_lead_time} flights`,
      lead === null || lead >= c.min_median_lead_time),
    metricCard('precision', fmt(m.precision, 3), '', true),
    metricCard('engines scored', fmt(m.engines_scored, 0), `${fmt(m.faulted_engines, 0)} faulted`,
      true),
  ].join('');
}

function chart(id, config) {
  if (state.charts[id]) state.charts[id].destroy();
  state.charts[id] = new Chart($(id), config);
  return state.charts[id];
}

function renderFleetChart(result) {
  $('fleet-chart-title').textContent = `${result.severity_feature} by engine`;
  const datasets = [];
  const alerts = [];
  Object.entries(result.series).forEach(([engineId, s]) => {
    const engine = result.engines.find((e) => e.engine_id === engineId);
    const colour = engine.faulted ? COLOURS.faulted
      : engine.sensor_fault ? COLOURS.sensor : COLOURS.healthy;
    datasets.push({
      label: engineId,
      data: s.flight.map((f, i) => ({ x: f, y: s.feature[i] })),
      borderColor: colour,
      borderWidth: engine.faulted || engine.sensor_fault ? 1.6 : 1,
      borderDash: engine.sensor_fault ? [5, 3] : [],
      pointRadius: 0,
      tension: 0.15,
    });
    if (engine.first_alert_flight !== null) {
      const idx = s.flight.findIndex((f) => f >= engine.first_alert_flight);
      if (idx >= 0) alerts.push({ x: s.flight[idx], y: s.feature[idx] });
    }
  });
  datasets.push({
    label: 'first alert',
    data: alerts,
    borderColor: COLOURS.accent,
    backgroundColor: COLOURS.accent,
    showLine: false,
    pointRadius: 4,
  });
  chart('fleet-chart', {
    type: 'line',
    data: { datasets },
    options: {
      parsing: false,
      plugins: { legend: { display: false }, tooltip: { mode: 'nearest', intersect: false } },
      scales: {
        x: { type: 'linear', title: { display: true, text: 'flight' } },
        y: { title: { display: true, text: result.severity_feature } },
      },
    },
  });
}

function truthPill(engine) {
  if (engine.faulted) return '<span class="pill faulted">faulted</span>';
  if (engine.sensor_fault) return '<span class="pill sensor">sensor fault</span>';
  return '<span class="pill healthy">healthy</span>';
}

function outcomePill(engine) {
  if (engine.detected) return '<span class="pill detected">detected</span>';
  if (engine.faulted) return '<span class="pill missed">missed</span>';
  if (engine.false_alarm) return '<span class="pill false-alarm">false alarm</span>';
  if (engine.exonerated_flights > 0) return '<span class="pill exonerated">exonerated</span>';
  return '<span class="pill clear">clear</span>';
}

function renderEngineTable(result) {
  const body = $('engine-table').querySelector('tbody');
  body.innerHTML = result.engines.map((e) => `
    <tr data-engine="${e.engine_id}">
      <td>${e.engine_id}</td>
      <td>${truthPill(e)}</td>
      <td class="num">${fmt(e.onset_flight, 0)}</td>
      <td class="num">${fmt(e.actionable_flight, 0)}</td>
      <td class="num">${fmt(e.first_alert_flight, 0)}</td>
      <td class="num">${fmt(e.lead_time, 0)}</td>
      <td class="num">${fmt(e.peak_confidence)}</td>
      <td>${outcomePill(e)}</td>
    </tr>`).join('');
  body.querySelectorAll('tr').forEach((tr) => {
    tr.addEventListener('click', () => {
      $('engine-select').value = tr.dataset.engine;
      showTab('engine');
      loadEngine(tr.dataset.engine);
    });
  });

  const select = $('engine-select');
  select.innerHTML = result.engines.map((e) => {
    const tag = e.faulted ? 'faulted' : e.sensor_fault ? 'sensor fault' : 'healthy';
    return `<option value="${e.engine_id}">${e.engine_id} — ${tag}</option>`;
  }).join('');
}

function renderDistributions(dist, spec) {
  const wrap = $('distributions');
  wrap.innerHTML = '';
  dist.features.forEach((f, index) => {
    if (f.missing) return;
    const card = document.createElement('div');
    card.className = 'chart-card';
    const overlap = f.healthy_beyond_onset;
    const flag = overlap > 0.02
      ? `<span class="warn-tag">${(overlap * 100).toFixed(1)}% of healthy flights already beyond onset</span>`
      : `<span class="ok-tag">clear of the healthy fleet</span>`;
    card.innerHTML = `
      <div class="chart-head">
        <h4>${f.symptom} <small>${f.feature}${f.units ? ` · ${f.units}` : ''}</small></h4>
        ${flag}
      </div>
      <canvas id="dist-${index}" height="118"></canvas>
      <p class="caption">onset ${f.onset} → saturation ${f.saturation} ·
        healthy p95 ${fmt(f.healthy_p95)} · faulted median ${fmt(f.faulted_median)} ·
        ${(f.faulted_beyond_onset * 100).toFixed(0)}% of faulted flights beyond onset</p>`;
    wrap.appendChild(card);

    const thresholdLine = {
      id: `thresholds-${index}`,
      afterDatasetsDraw(c) {
        const { ctx, chartArea } = c;
        const first = f.centres[0];
        const width = f.centres[1] - f.centres[0];
        const span = chartArea.right - chartArea.left;
        [[f.onset, COLOURS.accent, 'onset'], [f.saturation, '#7fc4ff', 'saturation']]
          .forEach(([value, colour, label]) => {
            // Category axis: place the marker by interpolating the bin index it falls in.
            const fraction = (value - first + width / 2) / (f.centres.length * width);
            if (fraction < 0 || fraction > 1) return;
            const x = chartArea.left + fraction * span;
            ctx.save();
            ctx.strokeStyle = colour;
            ctx.setLineDash([4, 3]);
            ctx.lineWidth = 1.4;
            ctx.beginPath();
            ctx.moveTo(x, chartArea.top);
            ctx.lineTo(x, chartArea.bottom);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.fillStyle = colour;
            ctx.font = '10px system-ui';
            ctx.fillText(label, x + 3, chartArea.top + 10);
            ctx.restore();
          });
      },
    };

    chart(`dist-${index}`, {
      type: 'bar',
      data: {
        labels: f.centres.map((c) => c.toFixed(2)),
        datasets: [
          { label: 'healthy', data: f.healthy, backgroundColor: 'rgba(85,96,111,.85)' },
          { label: 'faulted', data: f.faulted, backgroundColor: 'rgba(229,83,75,.85)' },
          { label: 'sensor fault', data: f.sensor, backgroundColor: 'rgba(227,160,8,.8)' },
        ],
      },
      options: {
        plugins: { legend: { labels: { boxWidth: 10 } } },
        scales: {
          x: { stacked: true, ticks: { maxTicksLimit: 9 },
               title: { display: true, text: `${f.feature}${f.units ? ` (${f.units})` : ''}` } },
          y: { stacked: true, title: { display: true, text: 'engine-flights' } },
        },
      },
      plugins: [thresholdLine],
    });
  });
  if (!wrap.children.length) {
    wrap.innerHTML = '<p class="hint">No feature distributions available for this spec.</p>';
  }
  void spec;
}

/* ---------- engine drill-down ---------- */

function lineChart(id, rows, xKey, keys, options = {}) {
  const datasets = keys.map((key, i) => ({
    label: key,
    data: rows.map((r) => ({ x: r[xKey], y: r[key] })),
    borderColor: PALETTE[i % PALETTE.length],
    backgroundColor: PALETTE[i % PALETTE.length],
    borderWidth: 1.6,
    pointRadius: 0,
    tension: 0.2,
    yAxisID: options.axes && options.axes[key] ? options.axes[key] : 'y',
  }));
  chart(id, {
    type: 'line',
    data: { datasets },
    options: {
      parsing: false,
      interaction: { mode: 'index', intersect: false },
      plugins: { legend: { labels: { boxWidth: 10 } } },
      scales: Object.assign({
        x: { type: 'linear', title: { display: true, text: options.xLabel || xKey } },
        y: { title: { display: true, text: options.yLabel || '' } },
      }, options.extraScales || {}),
    },
    plugins: options.plugins || [],
  });
}

function markerPlugin(flights) {
  return {
    id: 'markers',
    afterDatasetsDraw(c) {
      const { ctx, chartArea, scales } = c;
      flights.filter((m) => m.value !== null && m.value !== undefined).forEach((m) => {
        const x = scales.x.getPixelForValue(m.value);
        if (Number.isNaN(x)) return;
        ctx.save();
        ctx.strokeStyle = m.colour;
        ctx.setLineDash([5, 3]);
        ctx.beginPath();
        ctx.moveTo(x, chartArea.top);
        ctx.lineTo(x, chartArea.bottom);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = m.colour;
        ctx.font = '10px system-ui';
        ctx.fillText(m.label, x + 3, chartArea.top + 10 + (m.offset || 0));
        ctx.restore();
      });
    },
  };
}

async function loadEngine(engineId) {
  const detail = await post('/api/engine', { yaml: state.yaml, seed: seed(), engine_id: engineId });
  const engine = state.run.engines.find((e) => e.engine_id === engineId);
  $('engine-detail').hidden = false;
  $('engine-verdict').innerHTML = `${truthPill(engine)} ${outcomePill(engine)}
    ${engine.first_alert_flight !== null
      ? `<span class="pill clear">first alert flight ${fmt(engine.first_alert_flight, 0)}</span>` : ''}`;

  const markers = markerPlugin([
    { value: engine.onset_flight, colour: COLOURS.faulted, label: 'fault onset' },
    { value: engine.actionable_flight, colour: COLOURS.muted, label: 'actionable', offset: 12 },
    { value: engine.first_alert_flight, colour: COLOURS.accent, label: 'alert', offset: 24 },
  ]);

  const continuous = detail.strand === 'continuous';
  const xKey = continuous ? 'time_s' : 'flight';

  const ignore = new Set([xKey, 'engine_id', 'flight', 'phase', 'time_s']);
  const paramKeys = Object.keys(detail.parameters[0] || {})
    .filter((k) => !ignore.has(k) && typeof detail.parameters[0][k] === 'number')
    .slice(0, 4);
  lineChart('chart-parameters', detail.parameters, xKey, paramKeys,
    { xLabel: continuous ? 'time (s), latest flight' : 'flight', plugins: continuous ? [] : [markers] });
  $('caption-parameters').textContent = continuous
    ? 'One flight of 1 Hz recording: the raw command and response traces.'
    : 'Cruise snapshots as recorded. Flight-to-flight condition changes swamp the fault.';

  if (detail.residuals.length) {
    lineChart('chart-residuals', detail.residuals, 'flight',
      Object.keys(detail.residuals[0]).filter((k) => k !== 'flight'),
      { xLabel: 'flight', plugins: [markers] });
    $('caption-residuals').textContent =
      'Measured minus model-expected, per engine and phase. Still noisy flight to flight.';
  } else {
    chartEmpty('chart-residuals');
    $('caption-residuals').textContent =
      'The continuous strand works on the recording directly: no residual stage.';
  }

  const featureKeys = Object.keys(detail.features[0] || {})
    .filter((k) => k !== 'flight')
    .slice(0, 5);
  lineChart('chart-features', detail.features, 'flight', featureKeys,
    { xLabel: 'flight', plugins: [markers] });

  const symptomKeys = Object.keys(detail.symptoms[0] || {}).filter((k) => k.startsWith('symptom.'));
  lineChart('chart-symptoms', detail.symptoms, 'flight', symptomKeys,
    { xLabel: 'flight', yLabel: 'membership', plugins: [markers] });

  const diag = detail.diagnosis.map((d) => ({
    flight: d.flight,
    confidence: d.confidence,
    declared: d.declared ? 1 : 0,
    exonerated: d.exonerated ? 1 : 0,
  }));
  lineChart('chart-diagnosis', diag, 'flight', ['confidence', 'declared', 'exonerated'],
    { xLabel: 'flight', yLabel: '0–1', plugins: [markers] });

  $('engine-evidence').textContent = detail.evidence
    ? `evidence at first alert — ${detail.evidence}`
    : 'no diagnosis declared for this engine';
  $('engine-recommendation').textContent = detail.evidence ? detail.recommendation : '';
}

function chartEmpty(id) {
  chart(id, { type: 'line', data: { datasets: [] }, options: { plugins: { legend: { display: false } } } });
}

/* ---------- iteration history ---------- */

function describeChange(previous, current) {
  if (!previous) return 'baseline';
  const bits = [];
  const a = previous.spec;
  const b = current.spec;
  b.symptoms.forEach((s) => {
    const before = a.symptoms.find((x) => x.name === s.name);
    if (before && before.onset !== s.onset) bits.push(`${s.name} onset ${before.onset}→${s.onset}`);
  });
  if (a.diagnosis.confidence_threshold !== b.diagnosis.confidence_threshold) {
    bits.push(`confidence ${a.diagnosis.confidence_threshold}→${b.diagnosis.confidence_threshold}`);
  }
  if (a.diagnosis.min_symptoms !== b.diagnosis.min_symptoms) {
    bits.push(`min symptoms ${a.diagnosis.min_symptoms}→${b.diagnosis.min_symptoms}`);
  }
  return bits.join(', ') || 'no threshold change';
}

function renderHistory() {
  const body = $('history-table').querySelector('tbody');
  body.innerHTML = state.history.map((h, i) => `
    <tr>
      <td class="num">${i + 1}</td>
      <td>${h.time}</td>
      <td class="num">seed ${h.seed}</td>
      <td class="num">${fmt(h.result.metrics.detection_rate, 3)}</td>
      <td class="num">${fmt(h.result.metrics.false_alarm_rate, 3)}</td>
      <td class="num">${fmt(h.result.metrics.median_lead_time_flights, 1)}</td>
      <td>${h.result.passed ? '<span class="pill detected">PASS</span>'
        : '<span class="pill missed">FAIL</span>'}</td>
      <td>${h.change}</td>
    </tr>`).reverse().join('');

  chart('history-chart', {
    type: 'line',
    data: {
      labels: state.history.map((_, i) => i + 1),
      datasets: [
        { label: 'detection rate', data: state.history.map((h) => h.result.metrics.detection_rate),
          borderColor: COLOURS.pass, pointRadius: 3 },
        { label: 'false alarm rate',
          data: state.history.map((h) => h.result.metrics.false_alarm_rate),
          borderColor: COLOURS.faulted, pointRadius: 3 },
        { label: 'median lead time / 100',
          data: state.history.map((h) => (h.result.metrics.median_lead_time_flights || 0) / 100),
          borderColor: COLOURS.accent, borderDash: [4, 3], pointRadius: 3 },
      ],
    },
    options: { scales: { x: { title: { display: true, text: 'iteration' } }, y: { min: 0 } } },
  });
}

/* ---------- plumbing ---------- */

const seed = () => Number($('dataset').value);

async function post(url, body) {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const detail = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(detail.detail || 'request failed');
  }
  return response.json();
}

function showTab(name) {
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.dataset.tab === name));
  document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('active', p.id === `tab-${name}`));
}

async function run() {
  $('running').hidden = false;
  $('spec-error').textContent = '';
  try {
    const [result, dist] = await Promise.all([
      post('/api/run', { yaml: state.yaml, seed: seed() }),
      post('/api/distributions', { yaml: state.yaml, seed: seed() }),
    ]);
    state.run = result;
    const previous = state.history.length ? state.history[state.history.length - 1].result : null;
    state.history.push({
      time: new Date().toLocaleTimeString(),
      seed: seed(),
      result,
      change: describeChange(previous, result),
    });
    renderGate(result);
    renderMetrics(result);
    renderFleetChart(result);
    renderEngineTable(result);
    renderDistributions(dist, result.spec);
    renderHistory();
    const selected = $('engine-select').value;
    if (!$('engine-detail').hidden && selected) loadEngine(selected);
  } catch (error) {
    $('spec-error').textContent = error.message;
  } finally {
    $('running').hidden = true;
  }
}

function selectSpec(id) {
  const spec = state.specs.find((s) => s.id === id);
  state.yaml = spec.yaml;
  state.baselineYaml = spec.yaml;
  $('yaml').value = spec.yaml;
  renderSpecControls(spec);
  state.history = [];
  run();
}

async function boot() {
  state.specs = await (await fetch('/api/specs')).json();
  $('spec-select').innerHTML = state.specs
    .map((s) => `<option value="${s.id}">${s.name} — ${s.strand}</option>`).join('');
  $('spec-select').addEventListener('change', (e) => selectSpec(e.target.value));
  $('dataset').addEventListener('change', () => run());
  $('run').addEventListener('click', () => run());
  $('reset-spec').addEventListener('click', () => selectSpec($('spec-select').value));
  $('toggle-yaml').addEventListener('click', () => {
    const area = $('yaml');
    area.hidden = !area.hidden;
  });
  $('yaml').addEventListener('input', (e) => { state.yaml = e.target.value; markDirty(); });
  $('yaml').addEventListener('change', () => run());
  $('engine-select').addEventListener('change', (e) => loadEngine(e.target.value));
  document.querySelectorAll('.tab').forEach((t) =>
    t.addEventListener('click', () => {
      showTab(t.dataset.tab);
      if (t.dataset.tab === 'engine' && $('engine-detail').hidden) loadEngine($('engine-select').value);
    }));
  selectSpec(state.specs[0].id);
}

boot();
