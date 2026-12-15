const $ = id => document.getElementById(id);
let selected = null, previewURL = null, lastResult = null, busy = false, configured = false;
let modelChoices = {};
const isVisualModel = () => modelChoices[$('model').value]?.variant === 'visual_only';

function error(message) { $('error').textContent = message; $('error').hidden = !message; }
function clearResult() {
  lastResult = null; $('result').hidden = true; $('empty').hidden = false;
  $('captions').replaceChildren(); $('retrieval').replaceChildren(); $('context').open = false;
  window.CaptionViz?.reset();
}
function controls() {
  $('generate').disabled = busy || !selected || !configured;
  $('model').disabled = busy || !configured; $('upload').disabled = busy;
  $('compare').disabled = busy || isVisualModel(); $('clear').disabled = busy;
  document.querySelectorAll('.sample').forEach(b => b.disabled = busy);
}
function choose(blob, name, sampleId = null) {
  if (busy) return;
  error('');
  if (!['image/jpeg','image/png','image/webp'].includes(blob.type)) return error('Please choose a JPG, PNG or WebP image.');
  if (blob.size > 12*1024*1024) return error('This image is too large. Please choose a file under 12 MB.');
  if (previewURL) URL.revokeObjectURL(previewURL);
  selected = {blob, name}; previewURL = URL.createObjectURL(blob);
  $('preview').src = previewURL; $('preview').hidden = false; $('upload-hint').hidden = true;
  $('clear').hidden = false; $('filename').textContent = name;
  $('filesize').textContent = blob.size > 1024*1024 ? `${(blob.size/1024/1024).toFixed(1)} MB` : `${Math.ceil(blob.size/1024)} KB`;
  document.querySelectorAll('.sample').forEach(b => b.classList.toggle('active', b.dataset.id === String(sampleId)));
  clearResult(); window.CaptionViz?.stage('image'); $('status').textContent = 'Ready to generate a caption.'; controls();
}
$('upload').addEventListener('change', e => {const f=e.target.files[0]; if(f) choose(f,f.name);});
$('dropzone').addEventListener('dragover', e => {e.preventDefault(); if(!busy) $('dropzone').classList.add('drag');});
$('dropzone').addEventListener('dragleave', () => $('dropzone').classList.remove('drag'));
$('dropzone').addEventListener('drop', e => {e.preventDefault(); $('dropzone').classList.remove('drag'); const f=e.dataTransfer.files[0]; if(f) choose(f,f.name);});
$('clear').addEventListener('click', () => {
  selected=null; if(previewURL) URL.revokeObjectURL(previewURL); previewURL=null;
  $('upload').value=''; $('preview').removeAttribute('src'); $('preview').hidden=true;
  $('upload-hint').hidden=false; $('clear').hidden=true; $('filename').textContent='Your image stays on this computer.';
  $('filesize').textContent=''; document.querySelectorAll('.sample').forEach(b=>b.classList.remove('active'));
  clearResult(); error(''); $('status').textContent='Choose an image to get started.'; controls();
});
$('model').addEventListener('change', () => {
  clearResult(); controls();
  $('compare-note').textContent = $('model').value === 'joint_10k'
    ? 'Matched 10k comparison: same training images, seed 42 and six-epoch budget.'
    : 'Uses image features without retrieved semantic conditioning.';
});
$('compare').addEventListener('change', clearResult);
$('generate').addEventListener('click', async () => {
  if(!selected || busy) return;
  busy=true; error(''); clearResult(); controls(); $('empty').hidden=true; $('loading').hidden=false;
  $('status').textContent='Generating locally… First-time model loading can take a little longer.';
  try {
    const response=await fetch(`/api/caption?model=${encodeURIComponent($('model').value)}&compare=${$('compare').checked?'1':'0'}&stream=1`,{method:'POST',headers:{'Content-Type':selected.blob.type},body:selected.blob});
    if(!response.ok){const failed=await response.json();throw new Error(failed.error || 'Caption generation failed.');}
    const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='',data=null;
    function consume(line){if(!line.trim())return;const event=JSON.parse(line);if(event.type==='error')throw new Error(event.error);if(event.type==='result'){data=event.data;}else{window.CaptionViz?.event(event);if(event.message)$('status').textContent=event.message+'…';}}
    while(true){const chunk=await reader.read();buffer+=decoder.decode(chunk.value||new Uint8Array(),{stream:!chunk.done});const lines=buffer.split('\n');buffer=lines.pop();for(const line of lines)consume(line);if(chunk.done)break;}
    if(buffer.trim())consume(buffer);if(!data)throw new Error('The connection closed before the caption finished. Please try again.');
    lastResult={...data,filename:selected.name};
    data.results.forEach((item,index)=>{
      const card=document.createElement('article'); card.className=`caption-card${index?' secondary':''}`;
      const label=document.createElement('p');label.className='caption-label';label.textContent=item.model;
      const caption=document.createElement('p');caption.className='caption-text';caption.textContent=item.caption || 'The model returned an empty caption.';
      card.append(label,caption);$('captions').append(card);
    });
    data.retrieved_training_captions.forEach((caption,index)=>{const li=document.createElement('li');li.textContent=caption;li.tabIndex=0;li.addEventListener('mouseenter',()=>window.CaptionViz?.neighbor(index+1));li.addEventListener('mouseleave',()=>window.CaptionViz?.neighbor(null));li.addEventListener('focus',()=>window.CaptionViz?.neighbor(index+1));li.addEventListener('blur',()=>window.CaptionViz?.neighbor(null));$('retrieval').append(li);});
    $('context').hidden=isVisualModel();
    $('timing').textContent=`${data.elapsed_seconds.toFixed(1)}s · ${data.device.toUpperCase()} · ${data.image_size.join(' × ')} px`;
    $('result').hidden=false; $('status').textContent='Caption ready. Try another image to explore the model.';
    window.CaptionViz?.finish(data);
  } catch(e){error(e.message || 'Unable to connect. Make sure the local server is still running.');$('empty').hidden=false;$('status').textContent='Please try again.';}
  finally{busy=false;$('loading').hidden=true;controls();}
});
$('copy').addEventListener('click', async()=>{if(!lastResult)return;try{await navigator.clipboard.writeText(lastResult.results[0].caption);$('copy').textContent='Copied';setTimeout(()=>$('copy').textContent='Copy caption',1600);}catch{error('Copy is unavailable in this browser. You can select the caption text or save the result.');}});
$('download').addEventListener('click',()=>{if(!lastResult)return;const url=URL.createObjectURL(new Blob([JSON.stringify(lastResult,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='caption-result.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
async function initialize(){
  try{
    const response=await fetch('/api/status');const s=await response.json();if(!response.ok)throw new Error(s.error);
    modelChoices = Object.fromEntries(s.models.map(m => [m.id, m]));
    $('model').replaceChildren();for(const m of s.models){const o=document.createElement('option');o.value=m.id;o.textContent=m.label;$('model').append(o);}
    $('model').value=s.default_model;configured=true;$('model').dispatchEvent(new Event('change'));
    for(const sample of s.samples){const b=document.createElement('button');b.className='sample';b.dataset.id=sample.id;b.title=sample.label;b.setAttribute('aria-label',`Use ${sample.label.toLowerCase()}`);const img=document.createElement('img');img.src=`/sample/${sample.id}`;img.alt=sample.label;b.append(img);b.addEventListener('click',async()=>{try{const r=await fetch(`/sample/${sample.id}`);if(!r.ok)throw new Error('Sample unavailable. Please upload your own image.');choose(await r.blob(),`${sample.label}.jpg`,sample.id);}catch(e){error(e.message);}});$('samples').append(b);}
    const study=s.active_study, means=study.seed_summary;
    $('training-count').textContent=study.training_images.toLocaleString();
    $('test-score').textContent=study.validation_CIDEr.toFixed(3);
    $('test-label').textContent='10k joint / validation CIDEr';
    $('epoch').textContent=study.selected_epoch;
    $('epoch-label').textContent='selected epoch / six maximum';
    $('study-description').textContent=`Default model: joint conditioning trained on ${study.training_images.toLocaleString()} images; seed ${study.seed}, selected epoch ${study.selected_epoch}. Validation uses ${study.validation_images.toLocaleString()} images. The reserved ${study.reserved_test_images.toLocaleString()} test images have not been scored.`;
    $('replication-description').textContent=`Across three seeds, validation CIDEr is ${means.joint.metrics.CIDEr.mean.toFixed(4)} for joint conditioning and ${means.visual.metrics.CIDEr.mean.toFixed(4)} for visual-only. These are validation-selected results, not test performance or per-image accuracy.`;
    $('comparison-description').textContent='Select Joint / 10k study for a comparison against the visual-only model trained on the same 10,000 images with the same seed and six-epoch budget. Captions can still contain repetitions or incorrect details.';
    controls();
  }catch(e){error(`Could not load saved models: ${e.message}. Keep the project’s local server running and refresh.`);$('status').textContent='Connection unavailable.';}
}
initialize();
