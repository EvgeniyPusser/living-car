(()=>{
  const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
  let data=globalThis.LIVING_CAR_POPULATION,seedIndex=0,cohort='collective',round=0,selected=0;
  const labels={mean_residual_damage:['Residual damage proxy',100,'%'],peak_contact_force_n:['Peak contact force',.001,'kN'],peak_passenger_acceleration_g:['Peak cabin acceleration',1,'g'],rms_passenger_acceleration_g:['RMS cabin acceleration',1,'g'],max_protected_intrusion_m:['Encroachment proxy',1000,'mm'],total_energy_cost_j:['Energy consumption',1,'J'],damage_curve_auc:['Damage learning-curve area',100,'%'],test_protection_violations:['Protection-envelope violations',1,'events']};
  const fmt=(v,d=3)=>Number(v).toLocaleString('en-US',{maximumFractionDigits:d});
  const esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
  const seed=()=>data.replicates[seedIndex],group=()=>seed().cohorts[cohort],vehicle=()=>group().vehicles[selected];
  function svgLine(curves,key){
    const w=590,h=245,l=53,r=15,t=15,b=34,scale=labels[key][1];
    const values=curves.flatMap(c=>c.points.map(p=>p[key]*scale));
    const hi=Math.max(.001,...values)*1.12,lo=Math.min(0,...values),x=n=>l+n/data.config.rounds*(w-l-r),y=n=>t+(hi-n)/(hi-lo)*(h-t-b);
    let s=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Learning curves from recorded policies">`;
    for(let i=0;i<=4;i++){const v=hi-(hi-lo)*i/4,yy=y(v);s+=`<path d="M${l},${yy}H${w-r}" stroke="#30483c"/><text x="${l-8}" y="${yy+4}" text-anchor="end" fill="#85a393" font-size="10">${fmt(v,2)}</text>`;}
    for(let n=0;n<=data.config.rounds;n++)s+=`<text x="${x(n)}" y="${h-10}" text-anchor="middle" fill="#85a393" font-size="10">${n}</text>`;
    for(const c of curves)s+=`<path d="${c.points.map((p,i)=>`${i?'L':'M'}${x(p.round)},${y(p[key]*scale)}`).join(' ')}" fill="none" stroke="${c.color}" stroke-width="2.5"/>`;
    s+=`<path d="M${x(round)},${t}V${h-b}" stroke="#b6a678" stroke-dasharray="3 4"/><text x="${w/2}" y="${h-1}" fill="#7a9b89" font-size="9" text-anchor="middle">Acquisition round</text><text x="${l}" y="10" fill="#7a9b89" font-size="9">${labels[key][2]}</text></svg>`;
    return s;
  }
  function scatter(){
    const w=590,h=245,l=52,r=18,t=15,b=33,all=['isolated','collective'].flatMap(c=>seed().cohorts[c].vehicles.map(v=>({...v,cohort:c}))),front=new Set(seed().pareto_vehicle_ids);
    const energies=all.map(v=>v.test_metrics.total_energy_cost_j),damages=all.map(v=>v.test_metrics.mean_residual_damage*100);
    const minE=Math.min(...energies)*.9,maxE=Math.max(...energies)*1.1,minD=Math.min(...damages)*.9,maxD=Math.max(...damages)*1.1;
    const x=v=>l+(v-minE)/Math.max(1e-8,maxE-minE)*(w-l-r),y=v=>t+(maxD-v)/Math.max(1e-8,maxD-minD)*(h-t-b);
    let s=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Final population damage versus energy, true overlapping points">`;
    for(let i=0;i<=4;i++){const a=minE+(maxE-minE)*i/4,d=minD+(maxD-minD)*i/4;s+=`<path d="M${l},${y(d)}H${w-r}" stroke="#30483c"/><text x="${l-8}" y="${y(d)+4}" text-anchor="end" fill="#85a393" font-size="10">${fmt(d,2)}</text><text x="${x(a)}" y="${h-12}" text-anchor="middle" fill="#85a393" font-size="10">${fmt(a,0)}</text>`;}
    for(const v of all)s+=`<circle cx="${x(v.test_metrics.total_energy_cost_j)}" cy="${y(v.test_metrics.mean_residual_damage*100)}" r="${front.has(v.id)?5:3.5}" fill="${v.cohort==='collective'?'#90dfbd':'#bbc3ce'}" opacity=".55" stroke="${front.has(v.id)?'#f4e9b3':'none'}" stroke-width="1.4"><title>${esc(v.id)} · ${fmt(v.test_metrics.total_energy_cost_j)} J · ${fmt(v.test_metrics.mean_residual_damage*100)}% damage</title></circle>`;
    return s+`<text x="${w/2}" y="${h}" fill="#85a393" font-size="9" text-anchor="middle">Energy · J / vertical axis: damage · %</text></svg>`;
  }
  function detail(){
    const v=vehicle(),p=v.policy_history[round],events=data.events.filter(e=>e.vehicle_id===v.id),applied=v.transfers.filter(t=>t.round<=round);
    $('#vehicle-name').textContent=v.id;
    const pairs=[['Genotype',v.genotype_id],['Generation',v.generation],['Physical parents',v.parents.length?v.parents.join(', '):'Founder specification'],['Body mass',fmt(v.phenotype.mass_kg,0)+' kg'],['Mechanical DOFs',v.phenotype.degrees_of_freedom],['Sensors / actuators',v.phenotype.sensors+' / '+v.phenotype.actuators],['Memory at round '+round,events.filter(e=>e.round<=round).length+' observations'],['Validated updates',applied.length]];
    $('#identity').innerHTML=pairs.map(([a,b])=>`<dt>${esc(a)}</dt><dd>${esc(b)}</dd>`).join('');
    $('#inherited').textContent=`Founder ${data.founder_id}. Initial controller gains ${data.founder_genotype.inherited_policy.gains.join(' / ')}. No manufacturing mutation has occurred in this Phase 1 cohort.`;
    $('#policy-history').innerHTML=v.policy_history.filter(p=>p.round<=round).map(p=>`<div class="policy-row"><span>R${p.round}</span><span>${p.gains.join(' / ')}</span><span>${esc(p.source.replaceAll('_',' '))}</span></div>`).join('');
    const donor=seed().recommendations.filter(d=>d.round<=round&&d.donors.includes(v.id));
    $('#passed-on').textContent=donor.length?donor.map(d=>`${d.patch_id}: contributed experience to a ${d.validation.accepted?'validated':'rejected'} proposal; ${d.recipient_ids.length} recipients.`).join(' '):'No selected recommendation used this individual as a source by this round.';
    const visible=events.filter(e=>e.round<=round);
    $('#events').innerHTML=visible.length?visible.map((e,i)=>`<tr><td>${e.round}</td><td>${fmt(e.condition.speed_mps,2)}</td><td>${e.action}</td><td>${fmt(e.metrics.mean_residual_damage*100)}% / ${fmt(e.reference_metrics.mean_residual_damage*100)}%</td><td>${fmt(e.metrics.total_energy_cost_j,1)}</td><td><button data-event="${i}">Before / after ↗</button></td></tr>`).join(''):'<tr><td colspan="6">No acquired experience at this round.</td></tr>';
    $('#event-detail').hidden=true;
    $$('[data-event]').forEach(b=>b.onclick=()=>{const e=visible[+b.dataset.event];$('#event-detail').hidden=false;$('#event-detail').textContent=JSON.stringify({event_id:e.id,trial_id:e.trial_id,reference_trial_id:e.reference_trial_id,condition:e.condition,before:e.before,after:e.after},null,2);});
  }
  function recommendations(){
    const rows=seed().recommendations.filter(d=>d.round<=round);
    $('#recommendations').innerHTML=rows.length?rows.map(d=>`<details><summary><span class="badge ${d.validation.accepted?'':'rejected'}">${d.validation.accepted?'ACCEPTED':'REJECTED'}</span><span>Round ${d.round} · gains ${d.policy.gains.join(' / ')} · ${d.donors.length} sources → ${d.recipient_ids.length} recipients</span></summary><p>${esc(d.validation.reason)}</p><p>Changed context: ${esc(d.hypothesis.changed_context)}. ${d.source_events.length} recorded source events. Validation pass fraction: ${fmt(d.validation.validation_pass_fraction*100,0)}% of this finite test suite; this is not a safety confidence probability.</p><div class="table-wrap"><table><thead><tr><th>Validation speed</th><th>Damage reference → candidate</th><th>Force reference → candidate · kN</th><th>Cabin reference → candidate · g</th><th>Constraints</th></tr></thead><tbody>${d.validation.cases.map(c=>`<tr><td>${c.condition.speed_mps} m/s</td><td>${fmt(c.reference.mean_residual_damage*100)} → ${fmt(c.candidate.mean_residual_damage*100)}%</td><td>${fmt(c.reference.peak_contact_force_n/1000)} → ${fmt(c.candidate.peak_contact_force_n/1000)}</td><td>${fmt(c.reference.peak_passenger_acceleration_g)} → ${fmt(c.candidate.peak_passenger_acceleration_g)}</td><td>${c.constraints_pass?'pass':'FAIL'}</td></tr>`).join('')}</tbody></table></div><p>Patch ${esc(d.patch_id)} · proof ${esc(d.validation.id)} · hardware ${esc(d.hardware_id)}</p></details>`).join(''):'<p class="muted">No transfer recommendation has been evaluated by this round.</p>';
  }
  function render(){
    const r=seed(),g=group();selected=Math.min(selected,g.vehicles.length-1);
    $('#round-value').textContent=`${round} / ${data.config.rounds}`;
    $('#size').textContent=g.vehicles.length;
    $('#observations').textContent=g.vehicles.length*round;
    $('#transfers').textContent=g.vehicles.reduce((sum,v)=>sum+v.transfers.filter(t=>t.round<=round).length,0);
    const recs=r.recommendations.filter(d=>d.round<=round);$('#patch-count').textContent=recs.filter(d=>d.validation.accepted).length+' / '+recs.filter(d=>!d.validation.accepted).length;
    $('#population').innerHTML=g.vehicles.map((v,i)=>{const p=v.policy_history[round],shared=v.transfers.some(t=>t.round<=round);return `<button class="vehicle ${i===selected?'selected':''} ${shared?'shared':''}" data-vehicle="${i}"><b>${v.id.split('-').at(-1).toUpperCase()}</b><span class="gain">${p.gains.join(' / ')}</span><span>gains · low / high speed</span><span>Final damage ${fmt(v.test_metrics.mean_residual_damage*100,2)}%</span></button>`;}).join('');
    $$('[data-vehicle]').forEach(b=>b.onclick=()=>{selected=+b.dataset.vehicle;render();});
    const curves=['isolated','collective'].map(c=>({points:r.cohorts[c].learning_curve,color:c==='collective'?'#91e2c2':'#b9c4d0'}));
    $('#learning-chart').innerHTML=svgLine(curves,$('#curve-metric').value);
    $('#pareto-chart').innerHTML=scatter();
    const a=r.cohorts.isolated,b=r.cohorts.collective;
    $('#budget').textContent=`Seed ${r.seed}: ${a.training_event_count} vs ${b.training_event_count} acquisitions; ${a.training_trial_requests} vs ${b.training_trial_requests} training trial requests. Collective validation adds ${b.validation_trial_requests} requests. Across the experiment: ${data.compute.unique_exact_assays} distinct exact MuJoCo assays, ${data.compute.trial_requests} requests including repeats.`;
    detail();recommendations();
  }
  function load(value){
    if(value?.schema_version!==1||!Array.isArray(value.replicates)||!value.replicates.length||!value.config||!Array.isArray(value.events))throw Error('Expected a Phase 1 population experiment JSON.');
    data=value;seedIndex=0;selected=0;round=data.config.rounds;
    $('#seed').innerHTML=data.replicates.map((r,i)=>`<option value="${i}">${r.seed}</option>`).join('');
    $('#round').max=data.config.rounds;$('#round').value=round;
    $('#uncertainty').innerHTML=Object.entries(data.paired_changes_collective_minus_isolated).map(([k,v])=>{const [name,scale,unit]=labels[k];return `<tr><td>${name} · ${unit}</td><td>${v.mean>0?'+':''}${fmt(v.mean*scale,5)}</td><td>${v.ci95?v.ci95.map(x=>fmt(x*scale,5)).join(' to '):'Not estimable (one seed)'}</td><td>${v.independent_seed_count}</td></tr>`;}).join('');
    const p=[['Experiment',data.experiment_id],['Source SHA-256',data.source_sha256],['Software',`Python ${data.software.python} · NumPy ${data.software.numpy} · MuJoCo ${data.software.mujoco}`],['Training speeds',data.splits.training_speeds_mps.join(', ')+' m/s'],['Validation speeds',data.splits.validation_speeds_mps.join(', ')+' m/s'],['Final-test speeds',data.splits.test_speeds_mps.join(', ')+' m/s']];
    $('#provenance').innerHTML=p.map(([a,b])=>`<dt>${esc(a)}</dt><dd>${esc(b)}</dd>`).join('');
    $('#limitations').innerHTML=data.limitations.map(v=>`<li>${esc(v)}</li>`).join('');
    $('#loading').hidden=true;$('#lab').hidden=false;render();
  }
  $('#seed').onchange=e=>{seedIndex=+e.target.value;selected=0;render();};
  $('#round').oninput=e=>{round=+e.target.value;render();};
  $('#curve-metric').onchange=render;
  $$('[data-group]').forEach(b=>b.onclick=()=>{cohort=b.dataset.group;$$('[data-group]').forEach(x=>x.classList.toggle('active',x===b));render();});
  $('#upload').onchange=async e=>{try{load(JSON.parse(await e.target.files[0].text()));}catch(error){alert(error.message);}};
  $('#download').onclick=()=>{if(!data)return;const blob=new Blob([JSON.stringify(data,null,2)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='living-car-population.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);};
  try{load(data);}catch(e){$('#loading').classList.add('error');$('#loading').textContent='No valid experiment dataset loaded. Generate it with the Python population command. '+e.message;}
})();
