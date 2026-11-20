const fs=require('fs'),vm=require('vm');
// Runs the arena page's script against a stand-in DOM and the real arena data; fails if a view would be (nearly) blank.
// Run: node scripts/voxel_placement/arena_page_check.js <arena dir> [page.html]   (the dir holds arena.json and mesh_*.json)
const D=(process.argv[2]||'.').replace(/\/?$/,'/');
const html=fs.readFileSync(process.argv[3]||D+'arena.html','utf8');const js=html.match(/<script>([\s\S]*)<\/script>/)[1];
const log={putImage:[],drawImage:[],errors:[]};
function mkEl(tag){const el={tag,children:[],style:{},_html:'',className:'',
  set innerHTML(v){this._html=v;this.children=[]; // crude: create canvases/bar/sc children by markup
    const n=(v.match(/<canvas/g)||[]).length;this._q={};if(n)this._q.canvas=mkEl('canvas');if(/class="bar"/.test(v))this._q['.bar']=mkEl('div');if(/<i><\/i>/.test(v))this._q['.bar i']=mkEl('i');this._q['.sc']=mkEl('span');this._q.canvas&&(this._q['canvas']=this._q.canvas)},
  get innerHTML(){return this._html},
  appendChild(c){this.children.push(c);return c},
  querySelector(s){if(this._q&&this._q[s])return this._q[s];if(s==='canvas'&&this._q)return this._q.canvas;return mkEl('x')},
  getBoundingClientRect(){return {width:411.33,height:250}},
  getAttribute(a){return a==='height'?'250':null},
  getContext(){return ctx(this)},
  remove(){},set textContent(v){this._t=v},get textContent(){return this._t},addEventListener(){}, width:300,height:250,value:0};
  return el}
function ctx(owner){return new Proxy({},{get:(t,k)=>{if(k==='putImageData')return(img)=>{let nz=0;const a=img.data;for(let i=3;i<a.length;i+=4)if(a[i])nz++;log.putImage.push({w:img.width,h:img.height,nonzero:nz})};
  if(k==='drawImage')return(...a)=>log.drawImage.push(a.slice(1).join(','));return t[k]||(()=>{})},set:(t,k,v)=>{t[k]=v;return true}})}
const els={};
const doc={createElement:mkEl,querySelector(s){return els[s]||(els[s]=mkEl(s))},documentElement:{}};
const sandbox={document:doc,window:{},performance:{now:()=>Date.now()},devicePixelRatio:2,
  getComputedStyle:()=>({getPropertyValue:()=>'#888'}),requestAnimationFrame:()=>{},setInterval:()=>{},
  fetch:async u=>{const p=D+u.split('?')[0];return {json:async()=>JSON.parse(fs.readFileSync(p,'utf8'))}},
  ImageData:class{constructor(d,w,h){this.data=d;this.width=w;this.height=h}},Uint8ClampedArray,Float32Array,Int32Array,Uint32Array,
  console,Date,Math,JSON,Array,Promise,setTimeout,Object};
sandbox.addEventListener=()=>{};sandbox.window=sandbox;vm.createContext(sandbox);
// frame() calls requestAnimationFrame itself; capture it so we can step manually
let frameFn;sandbox.requestAnimationFrame=f=>{frameFn=f};
try{vm.runInContext(js+';globalThis.__t={frame,build,poll,get data(){return data},get fi(){return fi},get meshes(){return meshes}}',sandbox)}catch(e){console.log('LOAD ERROR',e.stack.split('\n').slice(0,4).join('\n'));process.exit(1)}
(async()=>{await new Promise(r=>setTimeout(r,500));await new Promise(r=>setTimeout(r,500));
  console.log('data?',!!sandbox.__t.data,'footprints',sandbox.__t.data&&sandbox.__t.data.footprints&&sandbox.__t.data.footprints.length,'meshes',Object.keys(sandbox.__t.meshes));
  for(let i=0;i<4;i++){try{sandbox.__t.frame();}catch(e){console.log('FRAME ERROR',e.stack.split('\n').slice(0,5).join('\n'));break}await new Promise(r=>setTimeout(r,60))}
  console.log('putImage calls',log.putImage.length,log.putImage.slice(0,6));console.log('drawImage',log.drawImage.slice(0,3));
  const bad=log.putImage.filter(p=>!Number.isInteger(p.w)||!Number.isInteger(p.h)||p.nonzero<20000);
  if(!log.putImage.length||bad.length){console.log('FAIL: blank or non-integer views',bad.length,'of',log.putImage.length);process.exit(1)}console.log('OK');})();
