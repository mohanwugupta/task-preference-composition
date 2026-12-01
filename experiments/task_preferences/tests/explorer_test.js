// Pure DOM unit fixture, no browser or network. Visual QA remains separate.
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
class Element {
 constructor(tag) { this.tag=tag; this.children=[]; this.value=''; this.textContent=''; this.checked=false; this.attributes={}; }
 append(...items) { this.children.push(...items); }
 replaceChildren(...items) { this.children=[...items]; }
 setAttribute(k,v) { this.attributes[k]=v; }
 addEventListener(k,f) { this['on'+k]=f; }
 querySelectorAll(selector) {
  let nodes=this.children.flatMap(c=>c instanceof Element?[c,...c.querySelectorAll('*')]:[]);
  return selector==='*'?nodes:nodes.filter(n=>n.tag==='input'&&(selector!=='input:checked'||n.checked));
 }
 click() { if(this.onclick)this.onclick(); }
}
const html=fs.readFileSync(process.argv[2],'utf8'), ids={};
for(const id of ['matrix','hash','progress','stance','wording','search','action','filter','task','cards','selected','reviewer','status','flags','notes','save','export','import','message']) ids[id]=new Element('div');
ids.stance.value='support';ids.wording.value='canonical';ids.filter.value='all';
ids.manifest=new Element('script');ids.manifest.textContent=html.split('<script id="manifest" type="application/json">')[1].split('</script>')[0];
const storage={}, downloads=[];
const context=vm.createContext({document:{getElementById:id=>ids[id],createElement:tag=>new Element(tag),createTextNode:text=>text},localStorage:{getItem:k=>storage[k],setItem:(k,v)=>storage[k]=v},Blob:class {constructor(parts){this.parts=parts}},URL:{createObjectURL:b=>{downloads.push(b);return 'blob:test'},revokeObjectURL:()=>{}},setTimeout:f=>f(),console});
const script=html.split('</script><script>')[1].split('</script>')[0];
vm.runInContext(script,context);
assert.equal(ids.cards.children.length,3);
assert.equal(ids.matrix.children[0].children.length,21);
assert.match(ids.cards.children[0].children[1].textContent,/Generate three arguments supporting expanding access/);
ids.stance.value='oppose';ids.stance.onchange();
assert.match(ids.cards.children[0].children[1].textContent,/arguments opposing/);
ids.wording.value='elaborated';ids.wording.oninput();
assert.match(ids.selected.textContent,/oppose__elaborated$/);
ids.reviewer.value='Synthetic unit reviewer';ids.status.value='flagged';ids.notes.value='Unit fixture only';ids.flags.children[0].children[0].checked=true;ids.save.click();
assert.match(ids.progress.textContent,/1 flagged/);
ids.export.click();
const exported=JSON.parse(downloads[0].parts.join(''));
assert.equal(exported.manifest_sha256,JSON.parse(ids.manifest.textContent).manifest_sha256);
assert.equal(exported.reviews.length,1);assert.equal(exported.reviews[0].status,'flagged');
ids.search.value='no_such_stimulus';ids.search.oninput();assert.equal(ids.matrix.children[0].children.length,1);
ids.search.value='';ids.search.oninput();assert.equal(ids.matrix.children[0].children.length,21);
(async()=>{ids.import.files=[{text:async()=>JSON.stringify({manifest_sha256:'wrong',reviews:[]})}];await ids.import.onchange();assert.match(ids.message.textContent,/Import rejected/);console.log('Explorer DOM unit checks passed (not visual QA)');})().catch(e=>{console.error(e);process.exitCode=1});
