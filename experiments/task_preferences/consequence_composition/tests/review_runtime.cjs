// Pure JavaScript unit harness: no browser/UI automation and no network.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2],'utf8');const script=html.match(/<script>([\s\S]*)<\/script>/)[1];
const elements={};function element(){return {value:'',textContent:'',disabled:false,children:[],add(x){this.children.push(x)},append(x){this.children.push(x)},replaceChildren(){this.children=[]},addEventListener(){},click(){}}}
const memory=new Map();const context={document:{getElementById(id){return elements[id]??=element()},createElement(){return element()}},localStorage:{getItem(k){return memory.get(k)||null},setItem(k,v){memory.set(k,v)}},Option:function(t,v){this.text=t;this.value=v},Blob,URL,Date,alert(message){throw Error(message)}};vm.createContext(context);vm.runInContext(script,context);
assert.equal(vm.runInContext('rows.length',context),4237);assert.match(elements.position.textContent,/1 \/ 4237/);
elements.kind.value='outcome';vm.runInContext('filter()',context);assert.equal(vm.runInContext('filtered.length',context),73);
elements.kind.value='task';elements.count.value='3';vm.runInContext('filter()',context);assert.equal(vm.runInContext('filtered.length',context),1944);assert.equal(vm.runInContext('filtered[index].text',context),elements.text.textContent);
elements.decision.value='methodological_issue';elements.notes.value='Review fixture: actor binding';vm.runInContext('save()',context);assert.equal(memory.size,1);vm.runInContext('show()',context);assert.equal(elements.notes.value,'Review fixture: actor binding');
elements.search.value='NO_MATCHING_STIMULUS_XXXX';vm.runInContext('filter()',context);assert.equal(elements.text.textContent,'No matching stimuli');assert.equal(elements.notes.disabled,true);
console.log(JSON.stringify({status:'pass',inventory:4237,outcomes_including_reference:73,triples:1944,checks:['script initialization','kind/count filters','exact text display','local note save/load','empty result handling'],scope:'Pure JavaScript unit harness; browser host unavailable, visual QA pending researcher review'},null,2));
