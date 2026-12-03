const form=document.querySelector('#claim-form');
const result=document.querySelector('#prediction-result');
const error=document.querySelector('#form-error');
const button=document.querySelector('#predict-button');
const status=document.querySelector('#model-status');
const category=document.querySelector('#vehicle-category');
const basePolicy=document.querySelector('#base-policy');
const policyType=document.querySelector('#policy-type');
const validPairs=new Set(['Sport|Liability','Sport|Collision','Sport|All Perils','Sedan|Liability','Sedan|Collision','Sedan|All Perils','Utility|Liability','Utility|Collision','Utility|All Perils']);
const escapeHtml=value=>String(value??'').replace(/[&<>"']/g,char=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));

function suggestPolicyType(){
  if(validPairs.has(`${category.value}|${basePolicy.value}`))policyType.value=`${category.value} - ${basePolicy.value}`;
}
category.addEventListener('change',suggestPolicyType);
basePolicy.addEventListener('change',suggestPolicyType);

fetch('/api/status').then(response=>response.json()).then(data=>{
  status.textContent=data.ready?`Selected model: ${data.model} · ${data.accuracy}% held-out accuracy`:'The top-accuracy classifier is selected automatically when you predict.';
}).catch(()=>{});

form.addEventListener('submit',async event=>{
  event.preventDefault();
  error.hidden=true;
  result.hidden=true;
  if(!form.reportValidity())return;
  button.disabled=true;
  button.querySelector('span:first-child').textContent='Preparing model and predicting…';
  const payload=Object.fromEntries(new FormData(form).entries());
  payload.RepNumber='8';
  payload.Year='1995';
  try{
    const response=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const data=await response.json();
    if(!response.ok)throw new Error(data.detail||data.error||'The prediction could not be completed.');
    const flagged=data.class===1;
    const reasons=(data.explanation||[]).map(item=>{
      const direction=item.direction==='increased'?'toward the fraud-labeled class':'away from the fraud-labeled class';
      return `<div class="reason-item"><span class="reason-main"><strong>${escapeHtml(item.label)}</strong> · This claim: ${escapeHtml(item.value)}</span><span class="reason-direction">${escapeHtml(item.display_impact)} ${direction}</span><span class="reason-basis">${escapeHtml(item.explanation)}.</span></div>`;
    }).join('');
    result.className=`prediction-result ${flagged?'result-review':'result-clear'}`;
    result.innerHTML=`<div class="result-top"><span class="result-symbol">${flagged?'!':'✓'}</span><div><span class="result-overline">${escapeHtml(data.model)} · MODEL OUTPUT</span><h2>${flagged?'Flagged for review':'No fraud flag predicted'}</h2></div><span class="result-score">${escapeHtml(data.fraud_score)}%<small>${escapeHtml(data.score_label)}</small></span></div><p>${flagged?'The model predicts the class labeled as fraudulent in the training data. A trained reviewer would need to assess all supporting evidence.':'The model predicts the non-fraud class. This does not establish that a claim is legitimate.'}</p><div class="explanation"><h3>Why this model made its prediction · SHAP</h3><p class="explanation-intro">Baseline fraud-class score: ${escapeHtml(data.shap_baseline)}. Positive contributions move toward the fraud-labeled class; negative contributions move away.</p><div class="reason-list">${reasons||'<p class="explanation-intro">No individual feature contribution stood out for this prediction.</p>'}</div></div><small class="result-footnote">${escapeHtml(data.explanation_method)} · ${escapeHtml(data.note)}</small>`;
    status.textContent=`Selected model: ${data.model} · ${data.accuracy}% held-out accuracy`;
    result.hidden=false;
    result.scrollIntoView({behavior:'smooth',block:'nearest'});
  }catch(exception){
    error.textContent=exception instanceof TypeError?'The prediction service could not be reached. Please try again in a moment.':exception.message;
    error.hidden=false;
  }finally{
    button.disabled=false;
    button.querySelector('span:first-child').textContent='Predict this claim';
  }
});
