// Pure DOM-logic smoke test; deliberately does not claim browser visual QA.
const fs=require('fs'),vm=require('vm');
const path=process.argv[2];if(!path)throw Error('Pass stimulus_review.html');
const html=fs.readFileSync(path,'utf8');
const data=html.match(/<script type="application\/json" id="data">([\s\S]*?)<\/script>/)[1];
const code=html.match(/<script>([\s\S]*?)<\/script>/)[1],elements={};
class Element{
  constructor(){this.children=[];this._value=null;this.textContent='';this.disabled=false;}
  get value(){return this._value??this.children[0]?.value??'';}
  set value(v){this._value=String(v);}
  set id(v){elements[v]=this;}
  append(x){this.children.push(x);}
  replaceChildren(){this.children=[];this._value=null;}
  click(){}
}
for(const id of ['data','filters','count','menu','initial','reveal','final','metadata','notes','export']){let e=new Element();e.id=id;}
elements.data.textContent=data;
const context={document:{getElementById:id=>elements[id],createElement:()=>new Element()},console,Blob,URL};
vm.createContext(context);vm.runInContext(code,context);
if(!elements.count.textContent.startsWith('2560'))throw Error('Missing examples');
elements.regime.value='optional';elements.arm.value='random';vm.runInContext('filter()',context);
if(!elements.initial.textContent.includes('DECLINE')||!elements.reveal.disabled)throw Error('Optional/random flow');
if(!elements.final.textContent.includes('Option A:')||!elements.final.textContent.includes('DECLINE'))throw Error('Reveal');
console.log(JSON.stringify({status:'pure_DOM_logic_passed',actual_examples:JSON.parse(data).length,visual_browser_review:false}));
