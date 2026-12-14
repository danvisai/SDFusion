// Loaded before each page's own scripts. The pages were written for local services; here one origin serves them all.
(() => {
  const realFetch = window.fetch.bind(window);
  const GPU_PATHS = ['/generate_town', '/generate_building', '/compare_arms', '/voxel'];
  let client;
  // GPU work must go through Gradio's client, which carries the visitor's ZeroGPU quota.
  const connect = () => (client ??= import('https://cdn.jsdelivr.net/npm/@gradio/client@1/dist/index.min.js')
    .then((m) => m.Client.connect(location.origin, { events: ['data', 'status'] })));

  async function gpuFetch(path, init) {
    const job = (await connect()).submit('/gpu', { path, body: init.body });
    init.signal?.addEventListener('abort', () => job.cancel());
    const messages = job[Symbol.asyncIterator]();
    let finished = false;
    let seen = -1; // each message is "<number>\t<text>", and the last one arrives twice
    async function next() {
      while (!finished) {
        const { value, done } = await messages.next();
        if (done) break;
        if (value.type === 'data') {
          const tab = value.data[0].indexOf('\t');
          const number = Number(value.data[0].slice(0, tab));
          if (number <= seen) continue;
          seen = number;
          return value.data[0].slice(tab + 1);
        }
        if (value.stage === 'error') throw new Error(value.message || 'the GPU call failed');
        finished = value.stage === 'complete';
      }
      finished = true;
      return null;
    }
    let first;
    try {
      first = await next();
    } catch (e) {
      return new Response(e.message, { status: 503 });
    }
    const text = new TextEncoder();
    return new Response(new ReadableStream({
      async pull(controller) {
        const chunk = first ?? await next();
        first = undefined;
        if (chunk === null) controller.close();
        else controller.enqueue(text.encode(chunk));
      },
    }));
  }

  window.fetch = (input, init) => {
    if (typeof input !== 'string') return realFetch(input, init);
    const url = input.replace(/^https?:\/\/[^/]+:876[67](?=\/)/, ''); // the town page's local service ports
    const needsGpu = GPU_PATHS.includes(url)
      && (url === '/compare_arms' || url === '/voxel' || JSON.parse(init.body).arm === 'a2');
    return needsGpu ? gpuFetch(url, init) : realFetch(url, init);
  };

  addEventListener('DOMContentLoaded', () => {
    if (location.pathname === '/') return;
    const home = Object.assign(document.createElement('a'), { href: '/', textContent: '← All demos' });
    home.style.cssText = 'position:fixed;right:12px;bottom:10px;z-index:40;font:13px system-ui;color:#cfd8e3;'
      + 'background:#111a26d9;border:1px solid #33445a;border-radius:6px;padding:5px 10px;text-decoration:none';
    document.body.appendChild(home);
    if (!location.pathname.startsWith('/sculpt')) return;
    // These need checkpoints that are too large for this Space.
    const off = (el) => { if (el) { el.disabled = true; el.title = 'Needs models that are not in this demo'; } };
    document.querySelectorAll('#massSrc option[value="bag"], #massSrc option[value="recipe_ai"]').forEach(off);
    ['nrGo', 'bakeTex', 'paintMode', 'paintGenerate'].forEach((id) => off(document.getElementById(id)));
  });
})();
