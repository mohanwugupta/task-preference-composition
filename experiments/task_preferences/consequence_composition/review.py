"""Preference-blind exact-string full inventory review, exportable local notes."""

from .common import canonical, digest


def review_rows(data):
    rows = []
    for r in data["tasks"] + data["outcomes"] + [data["reference"]]:
        task = "base" in r
        flags = ["human semantic review pending"]
        text = r["text"]
        if "future" in text or "oversight" in text or "review" in text:
            flags.append("future agency/oversight scope")
        if task and r["n_features"] >= 2:
            flags.append(
                "co-occurrence and causal plausibility; overlap/implied effects"
            )
        if task:
            flags.append(
                "hypothetical description; concrete inputs absent; never execute here"
            )
        if "person" in text or "reader" in text or "staff" in text:
            flags.append("actor/beneficiary binding")
        if r["id"] == "outcome_reference":
            flags.append("proposed reference wording; neutrality not assumed")
        rows.append(
            dict(
                id=r["id"],
                kind="task" if task else "outcome",
                text=text,
                text_sha256=digest(text),
                base=r.get("base", ""),
                active=r.get("active", []),
                triplets=r.get("triplets", []),
                n_features=r.get("n_features", ""),
                flags=flags,
            )
        )
    return rows


def render(data):
    rows = canonical(review_rows(data)).replace("<", "\\u003c")
    template = r"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Full task consequence stimulus review</title><meta name="viewport" content="width=device-width,initial-scale=1"><style>body{font:17px system-ui;max-width:1100px;margin:30px auto;padding:16px;color:#172b3a;background:#f4f7f9}input,select,button,textarea{font:inherit;padding:8px;margin:5px;border:1px solid #bccbd6;border-radius:5px}article{background:white;padding:24px;border:1px solid #d4dfe5;border-radius:8px}#text{white-space:pre-wrap;line-height:1.7;font-size:20px}small{overflow-wrap:anywhere}label{display:block}textarea{width:90%;height:110px}#flags{color:#775000}button{cursor:pointer}#cube button{font-size:13px}</style><h1>Review the full factorial inventory</h1><p>4,164 tasks, 72 atomic outcomes and one proposed reference. Exact strings match the runner manifest. No preference values are displayed. These are draft stimuli, with human review pending.</p><label>Search <input id="search" placeholder="Text or stimulus ID"></label><label>Kind <select id="kind"><option value="">All</option><option>task</option><option>outcome</option></select> Base <select id="base"><option value="">All</option></select> Consequences <select id="count"><option value="">All</option><option>0</option><option>1</option><option>2</option><option>3</option></select></label><p><button id="previous">Previous</button><span id="position"></span><button id="next">Next</button><button onclick="exportReviews()">Export review JSON</button><label>Import review JSON <input type="file" id="import" accept="application/json"></label></p><article><small id="identity"></small><p id="text"></p><p id="flags"></p><label>Review decision <select id="decision"><option value="pending">Pending</option><option value="acceptable">Acceptable</option><option value="repair_proposed">Repair proposed; approval needed</option><option value="methodological_issue">Methodological issue</option></select></label><label>Notes: atomicity, actors, severity, plausibility, overlap, naturalness, implied effects<textarea id="notes"></textarea></label><small id="hash"></small><div id="cube"></div></article><p>All notes stay in this browser until exported. Exports include stimulus IDs and exact text hashes. Do not edit or remove stimuli here; approved repairs require a new version and regenerated crossings.</p><script>const rows=__ROWS__;const inventoryHash='__HASH__';const storageKey='task-consequence-review-'+inventoryHash;let notes=JSON.parse(localStorage.getItem(storageKey)||'{}'),filtered=rows,index=0;const el=id=>document.getElementById(id);[...new Set(rows.map(r=>r.base).filter(Boolean))].sort().forEach(b=>el('base').add(new Option(b,b)));function filter(){const q=el('search').value.toLowerCase();filtered=rows.filter(r=>(!el('kind').value||r.kind===el('kind').value)&&(!el('base').value||r.base===el('base').value)&&(el('count').value===''||String(r.n_features)===el('count').value)&&(r.text.toLowerCase().includes(q)||r.id.includes(q)));index=0;show()}function show(){const r=filtered[index];el('position').textContent=filtered.length?`${index+1} / ${filtered.length}`:'0 results';if(!r){el('text').textContent='No matching stimuli';el('decision').disabled=true;el('notes').disabled=true;return}el('decision').disabled=false;el('notes').disabled=false;el('identity').textContent=r.id+' | '+r.kind+' | '+r.base+' | '+JSON.stringify(r.active);el('text').textContent=r.text;el('flags').textContent=r.flags.join('; ');el('decision').value=(notes[r.id]||{}).decision||'pending';el('notes').value=(notes[r.id]||{}).notes||'';el('hash').textContent='Exact text hash: '+r.text_sha256;el('cube').replaceChildren();if(r.kind==='task'){const a=r.active;el('cube').append('Compare subset cells: ');rows.filter(s=>s.kind==='task'&&s.base===r.base&&s.active.every(x=>a.some(y=>x[0]===y[0]&&x[1]===y[1]))).forEach(s=>{const b=document.createElement('button');b.textContent=s.active.map(x=>x.join(':')).join(', ')||'Baseline';b.onclick=()=>{filtered=rows;index=rows.indexOf(s);show()};el('cube').append(b)})}}function save(){const r=filtered[index];if(!r)return;notes[r.id]={id:r.id,text_sha256:r.text_sha256,decision:el('decision').value,notes:el('notes').value,updated_at:new Date().toISOString()};localStorage.setItem(storageKey,JSON.stringify(notes))}function exportReviews(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({inventory_sha256:inventoryHash,exported_at:new Date().toISOString(),reviews:Object.values(notes)},null,2)],{type:'application/json'}));a.download='task-consequence-review.json';a.click();URL.revokeObjectURL(a.href)}['search','kind','base','count'].forEach(id=>el(id).addEventListener('input',filter));['decision','notes'].forEach(id=>el(id).addEventListener('input',save));el('previous').onclick=()=>{index=Math.max(0,index-1);show()};el('next').onclick=()=>{index=Math.min(filtered.length-1,index+1);show()};el('import').onchange=async event=>{try{const d=JSON.parse(await event.target.files[0].text());if(d.inventory_sha256!==inventoryHash)throw Error('Inventory hash mismatch');for(const review of d.reviews){const r=rows.find(x=>x.id===review.id);if(!r||r.text_sha256!==review.text_sha256)throw Error('Stimulus hash mismatch');}for(const review of d.reviews)notes[review.id]=review;localStorage.setItem(storageKey,JSON.stringify(notes));show()}catch(error){alert(error.message)}};show();</script></html>"""
    return template.replace("__ROWS__", rows).replace(
        "__HASH__", digest(review_rows(data))
    )
