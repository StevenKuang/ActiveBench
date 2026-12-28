/* Local CLI bridge to an existing Chrome CDP session. No editor mutation. */
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const {WebSocket} = require('undici');

async function connection(tab) {
  const ws = new WebSocket(tab.webSocketDebuggerUrl);
  const pending = new Map();
  const errors = [];
  let id = 0;
  ws.addEventListener('message', event => {
    const message = JSON.parse(event.data);
    if (message.method === 'Runtime.exceptionThrown') errors.push(message.params.exceptionDetails);
    if (!message.id) return;
    const request = pending.get(message.id);
    if (!request) return;
    pending.delete(message.id);
    clearTimeout(request.timer);
    message.error ? request.reject(new Error(JSON.stringify(message.error))) : request.resolve(message.result);
  });
  const disconnected = () => {
    for (const request of pending.values()) {
      clearTimeout(request.timer);
      request.reject(new Error('Overview CDP connection closed'));
    }
    pending.clear();
  };
  ws.addEventListener('close', disconnected);
  ws.addEventListener('error', disconnected);
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => {ws.close(); reject(new Error('CDP connect timed out'));},15000);
    ws.addEventListener('open', () => {clearTimeout(timer); resolve();}, {once:true});
    ws.addEventListener('error', () => {clearTimeout(timer); reject(new Error('CDP connect failed'));}, {once:true});
  });
  const call = (method, params={}) => new Promise((resolve, reject) => {
    const requestId = ++id;
    const timer = setTimeout(() => {
      pending.delete(requestId);
      reject(new Error('Overview CDP request timed out: '+method));
    },300000);
    pending.set(requestId, {resolve, reject, timer});
    ws.send(JSON.stringify({id:requestId,method,params}));
  });
  const evaluate = async expression => {
    const result = await call('Runtime.evaluate', {expression, awaitPromise:true, returnByValue:true});
    if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
    return result.result?.value;
  };
  return {call, evaluate, errors, close:() => ws.close()};
}

const stateExpression = `(() => {
  const d=window.__editorDebug;
  if(!d) throw Error('The selected tab is not a running campaign editor');
  return {project:d.state.project,editor:{document:d.state.document,dirty:d.state.dirty,
    scene:d.state.sceneId,difficulty:d.state.difficulty,time:d.state.time}};
})()`;

async function main() {
  const [mode, portFile, editorUrl, filename, outputDir] = process.argv.slice(2);
  if (!['snapshot','render'].includes(mode) || !filename) throw new Error('Usage: node overview_capture.js snapshot|render CDP_PORT_FILE EDITOR_URL JSON_FILE [OUTPUT_DIR]');
  const port = fs.readFileSync(portFile,'utf8').split('\n')[0].trim();
  const endpoint = `http://127.0.0.1:${Number(port)}`;
  const tabs = await (await fetch(endpoint+'/json')).json();
  const editor = tabs.find(tab => tab.type==='page' && new URL(tab.url).origin === new URL(editorUrl).origin && !tab.url.includes('overview.html'));
  if (!editor) throw new Error('No existing editor tab matches '+editorUrl);
  const live = await connection(editor);
  try {
    const snapshot = await live.evaluate(stateExpression);
    if (mode === 'snapshot') {
      fs.writeFileSync(filename,JSON.stringify(snapshot));
      console.log(JSON.stringify({snapshot:filename,editor:snapshot.editor}));
      return;
    }
    const manifest = JSON.parse(fs.readFileSync(filename,'utf8'));
    if (!outputDir || !fs.statSync(outputDir).isDirectory()) throw new Error('Output directory is required');
    const renderUrl = new URL('/overview.html',editorUrl).href;
    const target = await (await fetch(endpoint+'/json/new?'+encodeURIComponent('about:blank'),{method:'PUT'})).json();
    let page;
    const report = {complete:false,renderer_errors:[],editor_before:snapshot.editor,scenes:[]};
    const saveReport = () => fs.writeFileSync(path.join(outputDir,'render-receipt.json'),JSON.stringify(report,null,2));
    saveReport();
    try {
      page = await connection(target);
      await page.call('Runtime.enable');
      await page.call('Page.enable');
      await page.call('Page.navigate',{url:renderUrl});
      const start = Date.now();
      while (!await page.evaluate('Boolean(window.__overview?.renderScene)')) {
        if (page.errors.length) throw new Error(JSON.stringify(page.errors));
        if (Date.now()-start>90000) throw new Error('Overview module did not initialize');
        await new Promise(resolve=>setTimeout(resolve,250));
      }
      for (const spec of manifest.specs) {
        report.active_scene = spec.scene_id;
        const file = path.join(outputDir,spec.scene_id+'.png');
        if (fs.existsSync(file)) throw new Error('Refusing to overwrite existing overview '+file);
        const started = Date.now();
        console.log(JSON.stringify({rendering:spec.scene_id}));
        const result = await page.evaluate(`window.__overview.renderScene(${JSON.stringify({project:manifest.project,spec})})`);
        if (!result?.image?.startsWith('data:image/png;base64,')) throw new Error('Renderer returned no PNG');
        const bytes = Buffer.from(result.image.split(',')[1],'base64');
        fs.writeFileSync(file,bytes,{flag:'wx'});
        const receipt = {scene_id:spec.scene_id,file:path.basename(file),bytes:bytes.length,
          sha256:crypto.createHash('sha256').update(bytes).digest('hex'),elapsed_s:(Date.now()-started)/1000,
          ...result.metadata};
        report.scenes.push(receipt);
        saveReport();
        console.log(JSON.stringify({rendered:spec.scene_id,bytes:bytes.length,elapsed_s:receipt.elapsed_s}));
      }
      const after = await live.evaluate(stateExpression);
      report.editor_after = after.editor;
      report.editor_state_unchanged = JSON.stringify(snapshot)===JSON.stringify(after);
      report.renderer_errors = page.errors;
      if (page.errors.length) throw new Error('Overview page reported runtime exceptions');
      if (!report.editor_state_unchanged) throw new Error('Source editor state changed during rendering; retained figures need review');
      report.complete = true;
      delete report.active_scene;
      saveReport();
    } catch (error) {
      report.error = String(error.stack||error);
      report.renderer_errors = page?.errors||[];
      try { report.editor_after = (await live.evaluate(stateExpression)).editor; }
      catch (readError) {report.editor_read_error = String(readError);}
      saveReport();
      throw error;
    } finally {
      // Close only our new export tab. Keep the author's editor, time and view.
      page?.close();
      await fetch(endpoint+'/json/close/'+target.id,{signal:AbortSignal.timeout(10000)});
      if (!report.complete) console.error('Overview incomplete; diagnostics and completed panels are preserved.');
    }
  } finally {live.close();}
}
main().catch(error=>{console.error(error.stack||error);process.exitCode=1;});
