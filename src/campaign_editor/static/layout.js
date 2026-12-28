// View preferences only. These controls never touch a project or submit a job.
const STORAGE_KEY = 'campaign_editor.layout.v1';
const initialized = new WeakMap();
const PANELS = [
  {key: 'scenes', button: 'toggle-scenes', panel: 'scene-sidebar', label: 'Scenes sidebar', short: 'scenes', collapsedClass: 'scenes-collapsed'},
  {key: 'inspector', button: 'toggle-inspector', panel: 'inspector-sidebar', label: 'Inspector sidebar', short: 'inspector', collapsedClass: 'inspector-collapsed'},
];

function readPreferences(view) {
  try {
    const saved = JSON.parse(view?.localStorage.getItem(STORAGE_KEY) || '{}');
    return Object.fromEntries(PANELS.map(({key}) => [key, typeof saved?.[key] === 'boolean' ? saved[key] : true]));
  } catch {
    return Object.fromEntries(PANELS.map(({key}) => [key, true]));
  }
}

/** Bind once after the editor DOM exists. Expanded defaults survive blocked storage. */
export function initLayout(doc = document) {
  if (initialized.has(doc)) return initialized.get(doc);
  const studio = doc.querySelector('.studio');
  if (!studio) return null;
  const state = readPreferences(doc.defaultView);
  const controls = PANELS.map(config => ({...config,
    buttonNode: doc.getElementById(config.button), panelNode: doc.getElementById(config.panel),
  })).filter(({buttonNode, panelNode}) => buttonNode && panelNode);

  const apply = config => {
    const {key, buttonNode, panelNode, label, short, collapsedClass} = config;
    const expanded = state[key];
    if (!expanded && panelNode.contains(doc.activeElement)) buttonNode.focus();
    panelNode.hidden = !expanded;
    buttonNode.setAttribute('aria-expanded', String(expanded));
    buttonNode.setAttribute('aria-controls', panelNode.id);
    const action = `${expanded ? 'Hide' : 'Show'} ${label}`;
    buttonNode.setAttribute('aria-label', action);
    buttonNode.title = action;
    const caption = buttonNode.querySelector('[data-layout-label]');
    if (caption) caption.textContent = short ? `${expanded ? 'Hide' : 'Show'} ${short}` : expanded ? 'Hide' : 'Show';
    buttonNode.classList.toggle('is-collapsed', !expanded);
    if (collapsedClass) studio.classList.toggle(collapsedClass, !expanded);
    else panelNode.parentElement.classList.toggle('is-collapsed', !expanded);
  };

  for (const config of controls) {
    apply(config);
    config.buttonNode.addEventListener('click', () => {
      state[config.key] = !state[config.key];
      apply(config);
      try { doc.defaultView?.localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch { /* Optional view preference. */ }
    });
  }
  const layout = {getState: () => ({...state})};
  initialized.set(doc, layout);
  return layout;
}
