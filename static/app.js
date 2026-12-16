const $ = id => document.getElementById(id);
let historyTurns = [];
function element(tag, text, cls = '') {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = cls;
  return node;
}
async function api(path, options) {
  const response = await fetch(path, options);
  if (response.status === 204) return;
  const data = await response.json();
  if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'Check your inputs.');
  return data;
}
function reset() {
  historyTurns = [];
  const intro = element('div', '', 'intro');
  intro.append(element('h1', 'What are you studying?'), element('p', 'Upload notes, then ask a question. Click a citation number to check the original passage.'));
  $('chat').replaceChildren(intro);
}
async function refresh() {
  const docs = await api('/documents');
  const scope = $('scope'), old = scope.value;
  scope.replaceChildren(new Option('All notes', ''));
  $('files').replaceChildren();
  for (const subject of new Set(docs.map(d => d.subject).filter(Boolean)))
    scope.add(new Option('Subject · ' + subject, 's' + subject));
  for (const doc of docs) {
    scope.add(new Option(doc.filename, 'd' + doc.doc_id));
    const row = element('div', '', 'row'), remove = element('button', 'Delete', 'plain');
    const label = element('div', doc.filename);
    label.append(document.createElement('br'), element('small', [doc.subject, doc.chunks + ' chunks'].filter(Boolean).join(' · ')));
    remove.onclick = async () => {
      if (!confirm('Delete ' + doc.filename + ' and all its chunks?')) return;
      try { await api('/documents/' + doc.doc_id, {method:'DELETE'}); reset(); await refresh(); }
      catch (e) { $('status').textContent = e.message; }
    };
    row.append(label, remove);
    $('files').append(row);
  }
  scope.value = old;
  if (scope.selectedIndex < 0) scope.selectedIndex = 0;
}
$('upload').onsubmit = async e => {
  e.preventDefault();
  const form = e.target, button = form.querySelector('button');
  button.disabled = true;
  $('status').textContent = 'Indexing notes…';
  try {
    const doc = await api('/documents/upload', {method:'POST', body:new FormData(form)});
    form.reset();
    await refresh();
    $('status').textContent = doc.filename + ' is indexed.';
  } catch (err) { $('status').textContent = err.message; }
  finally { button.disabled = false; }
};
$('ask').onsubmit = async e => {
  e.preventDefault();
  const question = $('question').value.trim(), chat = $('chat'), scope = $('scope').value;
  if (!question || e.target.querySelector('button').disabled) return;
  const state = historyTurns;
  const body = {question, history:state.slice(-6), mmr:true};
  if (scope) body[scope.startsWith('d') ? 'doc_id' : 'subject'] = scope.slice(1);
  chat.querySelector('.intro')?.remove();
  const reply = element('article', 'Searching notes…');
  chat.append(element('article', question, 'user'), reply);
  chat.scrollTop = chat.scrollHeight;
  $('question').value = '';
  const button = e.target.querySelector('button');
  button.disabled = true;
  try {
    const result = await api('/query', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    renderAnswer(reply, result);
    state.push({role:'user',content:question}, {role:'assistant',content:result.answer.slice(0,8000)});
  } catch (err) { reply.textContent = err.message; }
  finally { button.disabled = false; reply.scrollIntoView({block:'nearest'}); }
};
$('clear').onclick = $('scope').onchange = reset;
reset();
refresh().catch(e => $('status').textContent = e.message);

let sourceId = 0;
function renderAnswer(reply, {answer, sources}) {
  reply.replaceChildren();
  const panel = element('div', '', 'source-card');
  panel.id = 'source-' + ++sourceId;
  panel.hidden = true;
  let active;

  function closeSource() {
    panel.hidden = true;
    active?.setAttribute('aria-expanded', 'false');
    active?.focus();
    active = null;
  }

  function citation(number) {
    const source = sources[number - 1];
    const unit = /\.pdf$/i.test(source.filename) ? 'page' : 'section';
    const label = source.filename + ' · ' + unit + ' ' + source.page;
    const button = element('button', '[' + number + ']', 'citation');
    button.type = 'button';
    button.title = label;
    button.setAttribute('aria-label', 'Source ' + number + ', ' + label);
    button.setAttribute('aria-controls', panel.id);
    button.setAttribute('aria-expanded', 'false');
    button.onclick = () => {
      if (active === button) return closeSource();
      active?.setAttribute('aria-expanded', 'false');
      active = button;
      button.setAttribute('aria-expanded', 'true');
      const close = element('button', '×', 'source-close');
      close.type = 'button';
      close.setAttribute('aria-label', 'Close source');
      close.onclick = closeSource;
      const heading = element('div', '', 'source-heading');
      heading.append(element('strong', number + ' · ' + label), close);
      panel.replaceChildren(heading, element('p', source.snippet),
        element('small', 'Similarity ' + source.score.toFixed(3)));
      panel.hidden = false;
      panel.scrollIntoView({block:'nearest'});
    };
    return button;
  }

  // Append untrusted model output and document excerpts only as text nodes.
  let offset = 0;
  for (const match of answer.matchAll(/\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]/g)) {
    const numbers = match[1].split(',').map(Number);
    if (!numbers.every(n => sources[n - 1])) continue;
    reply.append(answer.slice(offset, match.index), ...numbers.map(citation));
    offset = match.index + match[0].length;
  }
  reply.append(answer.slice(offset));
  if (!offset && sources.length && !answer.includes("I couldn't find this in your notes")) {
    const row = element('div', 'Sources ', 'source-links');
    row.append(...sources.map((_, i) => citation(i + 1)));
    reply.append(row);
  }
  reply.append(panel);
  reply.onkeydown = e => {
    if (e.key === 'Escape' && active) closeSource();
  };
}
