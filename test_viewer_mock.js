/* Logic-level browser API mock. NOT a real browser rendering test. */
const assert=require("node:assert/strict"), fs=require("node:fs"), vm=require("node:vm"), path=require("node:path");
const root=__dirname, before=path.join(root,"demo-before","CARDINAL-Coverage.html"), after=path.join(root,"demo-after","coverage.json");
const page=fs.readFileSync(before,"utf8"), body=page.match(/<script type="application\/json" id="embedded-report">([\s\S]*?)<\/script>/)[1], code=page.match(/<script>([\s\S]*?)<\/script>/)[1];
let drawn=0, clicked=0, blob;
const ctx=new Proxy({}, {get(o,k){if(k==="fillRect")return()=>drawn++;if(["scale","clearRect","beginPath","moveTo","lineTo","closePath","fill","stroke","arc","strokeRect","setLineDash"].includes(k))return()=>{};return o[k]||(()=>{});}});
class N {
  constructor(tag="div"){this.tag=tag;this.textContent="";this.className="";this.style={};this.events={};this.children=[];this.attrs={};this.checked=true;this.value="";this.classList={toggle:(x,y)=>{this.attrs[x]=y;},remove:x=>delete this.attrs[x]};}
  addEventListener(name,fn){this.events[name]=fn;}
  append(...items){this.children.push(...items);}
  replaceChildren(...items){this.children=items;}
  setAttribute(k,v){this.attrs[k]=v;}
  getBoundingClientRect(){return {width:700,height:440};}
  getContext(){return ctx;}
  setPointerCapture(){}
  click(){clicked++;}
}
const all=new Map(), get=id=>{if(!all.has(id))all.set(id,new N());return all.get(id);};
get("embedded-report").textContent=body;get("cams").checked=false;
const doc={getElementById:get,createElement:t=>new N(t),querySelectorAll:s=>s===".zone"?get("zones").children.filter(n=>n.className==="zone"):[]};
let env={document:doc,window:{devicePixelRatio:1},Intl,Array,Number,Math,JSON,Error,String,ResizeObserver:class{observe(){}},
  URL:{createObjectURL:b=>{blob=b;return"blob:test"},revokeObjectURL:()=>{}},
  Blob,requestAnimationFrame:f=>f(),setTimeout:f=>f(),fetch:()=>{throw Error("Unexpected network access")}};
vm.createContext(env);vm.runInContext(code,env);
(async()=>{
 assert.equal(get("strong").textContent,"50,64 %");assert.equal(get("unknown").textContent,"49,36 %");assert.ok(drawn>0);
 const zones=doc.querySelectorAll(".zone");assert.ok(zones.length>0);
 zones[0].events.click();assert.equal(zones[0].attrs["aria-pressed"],"true");
 get("reset").events.click();assert.equal(zones[0].attrs["aria-pressed"],"false");
 let former=drawn;get("show-unknown").checked=false;get("show-unknown").events.change();assert.ok(drawn>former);
 get("show-unknown").checked=true;
 get("export").events.click();assert.equal(clicked,1);const saved=JSON.parse(await blob.text());assert.equal(saved.zones.length,zones.length);
 const fresh=fs.readFileSync(after,"utf8");await get("open-report").events.change({target:{files:[{size:fresh.length,text:async()=>fresh}],value:"x"}});
 assert.equal(get("strong").textContent,"100 %");assert.equal(get("unknown").textContent,"0 %");assert.equal(doc.querySelectorAll(".zone").length,0);
 await get("open-report").events.change({target:{files:[{size:10,text:async()=>"{\"schema\":\"bad\"}"}],value:"x"}});
 assert.match(get("error").textContent,/Отчёт не открыт/);assert.equal(get("strong").textContent,"100 %");
 let errflag=false;get("canvas").events.keydown({key:"ArrowRight",preventDefault:()=>{errflag=true;}});assert.equal(errflag,true);
 console.log("PASS mock DOM logic: embedded render, canvas draw-call path, zone selection/reset, filter, plan JSON, import, reject malformed, keyboard. Actual browser not tested.");
})().catch(err=>{console.error(err);process.exit(1);});
