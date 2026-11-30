const repoBase = 'https://github.com/Linxiushen/grasp-recovery-bench';
const policyOrder = ['bc_clean', 'bc_mixed', 'vision_controller', 'recovery_teacher'];

function enableTabKeys(container) {
  container.addEventListener('keydown', event => {
    const tabs = [...container.querySelectorAll('button[role="tab"]')];
    const current = tabs.indexOf(document.activeElement);
    if (current < 0) return;
    let next;
    if (event.key === 'ArrowRight') next = (current + 1) % tabs.length;
    else if (event.key === 'ArrowLeft') next = (current - 1 + tabs.length) % tabs.length;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = tabs.length - 1;
    else return;
    event.preventDefault();
    tabs[next].focus();
    tabs[next].click();
  });
}

function metric(label, value) {
  const cell = document.createElement('div');
  cell.className = 'metric';
  const small = document.createElement('small');
  small.textContent = label;
  const count = document.createElement('span');
  count.className = 'metric-value';
  count.textContent = value ? String(value.count) : '—';
  const denom = document.createElement('span');
  denom.className = 'metric-denom';
  denom.textContent = value ? `/ ${value.total}` : '';
  cell.append(small, count, denom);
  return cell;
}

function renderCondition(data, index) {
  const condition = data.conditions[index];
  document.getElementById('condition-name').textContent = condition.label;
  document.getElementById('condition-description').textContent = condition.description;
  document.getElementById('raw-report').href = condition.source;
  const delta = document.getElementById('delta');
  delta.replaceChildren();
  if (condition.bc_delta) {
    const value = document.createElement('strong');
    const points = Math.round(condition.bc_delta.delta * 100);
    value.textContent = `${points >= 0 ? '+' : ''}${points} pp`;
    const detail = document.createElement('span');
    const interval = condition.bc_delta.delta_ci95;
    detail.textContent = `Recovery BC versus clean-only BC · verified regrasp + goal, all 50 assigned seeds · conservative 95% interval ${Math.round(interval[0] * 100)} to ${Math.round(interval[1] * 100)} pp`;
    delta.append(value, detail);
  } else {
    const detail = document.createElement('span');
    detail.textContent = 'No fault · the recovery metric is not applicable';
    delta.append(detail);
  }
  const rows = document.getElementById('policy-rows');
  rows.replaceChildren();
  for (const id of policyOrder) {
    const policy = condition.policies[id];
    const row = document.createElement('div');
    row.className = 'policy-row';
    row.dataset.policy = id;
    const name = document.createElement('div');
    name.className = 'policy-name';
    const dot = document.createElement('span');
    dot.className = 'policy-dot';
    dot.setAttribute('aria-hidden', 'true');
    const title = document.createElement('span');
    title.textContent = policy.label;
    name.append(dot, title);
    row.append(name, metric('Goal', policy.goal), metric('Fault', policy.faults), metric('Regrasp', policy.strict));
    rows.append(row);
  }
  for (const [tabIndex, tab] of [...document.querySelectorAll('#condition-tabs button')].entries()) {
    tab.setAttribute('aria-selected', String(tabIndex === index));
    tab.tabIndex = tabIndex === index ? 0 : -1;
  }
}

function renderStress(data) {
  const table = document.getElementById('stress-table');
  const header = document.createElement('div');
  header.className = 'stress-row head';
  for (const label of ['CONDITION', 'ORIGINAL', 'SHIFTED +4 PX']) {
    const span = document.createElement('span');
    span.textContent = label;
    header.append(span);
  }
  table.append(header);
  for (const [key, label] of [['clean', 'No fault'], ['missed_grasp', 'Missed grasp'], ['dropped_object', 'Object dropped']]) {
    const row = document.createElement('div');
    row.className = 'stress-row';
    const title = document.createElement('span');
    title.textContent = label;
    row.append(title);
    for (const policy of ['vision_nominal', 'vision_shift_x4']) {
      const value = document.createElement('strong');
      const result = data.robustness[key][policy];
      value.textContent = `${result.count}/${result.total}`;
      row.append(value);
    }
    table.append(row);
  }
}

function renderVideos(data) {
  const tabs = document.getElementById('video-switch');
  const player = document.getElementById('rollout-video');
  const caption = document.getElementById('video-caption');
  const select = (index) => {
    const selected = data.videos[index];
    player.pause();
    player.src = selected.src;
    player.load();
    caption.textContent = `${selected.label} · held-out seed ${selected.seed}`;
    for (const [tabIndex, tab] of [...tabs.querySelectorAll('button')].entries()) {
      tab.setAttribute('aria-selected', String(tabIndex === index));
      tab.tabIndex = tabIndex === index ? 0 : -1;
    }
  };
  data.videos.forEach((video, index) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.setAttribute('role', 'tab');
    button.textContent = video.label;
    button.addEventListener('click', () => select(index));
    tabs.append(button);
  });
  enableTabKeys(tabs);
  select(0);
}

async function main() {
  const response = await fetch('data.json');
  if (!response.ok) throw new Error(`Data request failed: ${response.status}`);
  const data = await response.json();
  const tabs = document.getElementById('condition-tabs');
  data.conditions.forEach((condition, index) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.setAttribute('role', 'tab');
    button.textContent = condition.label;
    button.addEventListener('click', () => renderCondition(data, index));
    tabs.append(button);
  });
  enableTabKeys(tabs);
  renderCondition(data, 0);
  renderStress(data);
  renderVideos(data);
}

main().catch(error => {
  const target = document.getElementById('policy-rows');
  target.textContent = `Result data unavailable: ${error.message}`;
});
