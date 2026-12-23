/*
 * [INPUT] index.html 的控件和 app.js 中的本地模型、图像缓冲区与指标
 * [OUTPUT] 增强与检测共享选图入口、交互式对比、亮度直方图和键盘导航
 * [POS] 展示层仅复用本地推理结果。文件不离开浏览器。
 * [PROTOCOL]: Update this header on change, then check CLAUDE.md
 */
'use strict';
const stage = $('#stage');
const viewer = $('#dropZone');
const compare = $('#compareRange');
const views = [...document.querySelectorAll('[data-view]')];
const tabs = [...document.querySelectorAll('[data-page-target]')];
let busy = false;
let fusionTimer;
let sampleLoaded = false;

function drawWave() {
  const space = 'http://www.w3.org/2000/svg';
  const svg = $('#waves');
  for (let i = 0; i < 35; i++) {
    const line = document.createElementNS(space, 'path');
    line.setAttribute('d','M0,180 C420,'+(170-4*i)+' 560,'+(-70+6*i)+' 820,'+(75+i)+
      ' S1110,'+(-135+i*6)+' 1610,'+(100+i*4));
    line.setAttribute('fill','none');
    line.setAttribute('stroke','hsl('+(166+i*1.9)+' 90% 66% / '+(.08+i*.003)+')');
    line.setAttribute('stroke-width','.8');
    svg.append(line);
  }
}
function histogram() {
  const canvas = $('#histogram');
  const ctx = canvas.getContext('2d');
  const {width:w,height:h} = canvas;
  ctx.clearRect(0,0,w,h);
  ctx.fillStyle = '#ffffff0e';
  for(let n=1;n<8;n++) ctx.fillRect(n*w/8,0,2,h);
  for(let n=1;n<=3;n++) ctx.fillRect(0,n*h/3-2,w,2);
  const sets = [state.original,state.lam].filter(Boolean).map(rgb=>{
    const bins = new Uint32Array(128);
    for(const x of luminance(rgb,state.width,state.height)) bins[Math.min(127,Math.floor(x*128))]++;
    return Array.from(bins, x=>Math.sqrt(x));
  });
  const peak = Math.max(1,...sets.flat());
  sets.forEach((bins,i)=>{
    const color = i ? '#5bf8c5':'#939cff';
    const fade = ctx.createLinearGradient(0,0,0,h);
    fade.addColorStop(0,color+'cc');
    fade.addColorStop(1,color+'16');
    ctx.beginPath();
    bins.forEach((v,j)=>ctx.lineTo(j*w/127,h-(h-5)*v/peak));
    ctx.strokeStyle=color; ctx.lineWidth=2.5; ctx.stroke();
    ctx.lineTo(w,h);ctx.lineTo(0,h);
    ctx.fillStyle=fade;ctx.fill();
  });
  canvas.title='横轴从暗到亮，纵轴为像素数的平方根';
}
function setSplit() {
  stage.style.setProperty('--x',compare.value+'%');
  compare.setAttribute('aria-valuetext','原图 '+compare.value+'%');
}
function display(mode) {
  if(!state.lam) mode='original';
  stage.dataset.mode=mode;
  const visible=mode==='compare'?['lam','original']:[mode];
  for(const el of stage.querySelectorAll('canvas')) {
    el.classList.toggle('visible',visible.includes(el.id.replace('Canvas','')));
  }
  for(const button of views) {
    button.disabled=!state.lam && button.dataset.view!=='original';
    button.setAttribute('aria-pressed',String(button.dataset.view===mode));
  }
  $('.before').textContent=mode==='compare'?'原图':views.find(b=>b.dataset.view===mode).textContent;
}
function clearDetection() {
  for(const [i,c] of document.querySelectorAll('.detect-results canvas').entries()) {
    c.width=c.height=1;
    if(!state.lam) continue;
    const source=[$('#originalCanvas'),$('#enhancedCanvas'),$('#lamCanvas')][i];
    c.width=state.width; c.height=state.height;
    c.getContext('2d').drawImage(source,0,0);
  }
  $('.detect-results').hidden=!state.lam;
  $('.detect-results').classList.add('preview');
  $('#detectNote').textContent=state.lam?'已载入当前图像和增强结果，可比较三路检测。':$('#detectNote').dataset.hint;
}
function renderBars(rows) {
  const container=$('#psnrBars');
  container.replaceChildren();
  for (const row of rows.filter(item=>item.experiment.startsWith('enhance/test_'))) {
    const bar=document.createElement('div');
    const method=document.createElement('span');
    method.textContent=row.method;
    const line=document.createElement('i');
    line.style.setProperty('--value',Math.min(100,row.psnr/30*100)+'%');
    const value=document.createElement('span');
    value.textContent=row.psnr.toFixed(2);
    bar.append(method,line,value);
    container.append(bar);
  }
}
function showError(error) {
  const message=error.message || String(error);
  setStatus(message,'error');
  setProgress(message);
  const current=$('[data-page]:not(.is-hidden)');
  const note=current?.querySelector('.progress-note');
  if(note) note.textContent=message;
}
async function job(action) {
  if(busy) return;
  busy=true;
  const controls=[...document.querySelectorAll('.run button,.tools button,.range input,.video-controls input,.video-controls button,.detect-controls input,.detect-controls button,#resetButton,#fileInput')];
  const old=controls.map(el=>el.disabled);
  controls.forEach(el=>el.disabled=true);
  try {
    await action();
    setStatus('文件仅在当前设备处理');
  } catch(error) {
    showError(error);
  } finally {
    controls.forEach((el,i)=>el.disabled=old[i]);
    $('#enhanceButton').disabled=!state.original;
    $('#downloadButton').disabled=!state.lam;
    $('#detectButton').disabled=!state.lam;
    $('#videoRunButton').disabled=!state.videoFile || $('#videoSource').readyState<2;
    $('#videoDownloadButton').disabled=!state.videoOutputUrl;
    busy=false;
    if(!sampleLoaded && location.hash==='#enhance' && state.videoFile && !state.input) {
      sampleLoaded=true;
      sample('night-road.jpg');
    }
  }
}
async function enhance() {
  viewer.classList.add('running');
  $('#enhanceButton span').textContent='正在增强…';
  try {
    await runEnhancement();
    display('compare'); histogram(); clearDetection();
    if(!matchMedia('(prefers-reduced-motion:reduce)').matches) {
      const dest=compare.value+'%';
      $('#split').animate([{left:'86%'},{left:dest}],{duration:680,easing:'cubic-bezier(.2,.7,.2,1)'});
      $('#lamCanvas').animate([{clipPath:'inset(0 0 0 86%)'},{clipPath:'inset(0 0 0 '+dest+')'}],{duration:680,easing:'cubic-bezier(.2,.7,.2,1)'});
    }
  } finally {
    viewer.classList.remove('running');
    $('#enhanceButton span').textContent='运行增强';
  }
}
function pickingForDetection() {
  return !$('.detect-panel').classList.contains('is-hidden');
}
async function openImage(file, detect=pickingForDetection()) {
  if(!file) return;
  await loadFile(file);
  sampleLoaded=true;
  compare.value='48';setSplit();display('original');histogram();clearDetection();
  setProgress('已载入，可拖入另一张图替换。');
  $('#detectNote').textContent='正在生成 Multinex 和 LAM 图像…';
  await enhance();
  if(detect) await compareDetections();
}
function sample(path) {
  const detect=pickingForDetection();
  $('#sampleList').hidden=true;
  $('#choose').setAttribute('aria-expanded','false');
  return job(async()=>{
    const response=await fetch(path);
    if(!response.ok) throw new Error('示例图读取失败，请打开本地图片。');
    const blob=await response.blob();
    await openImage(new File([blob],path.split('/').pop(),{type:blob.type}),detect);
  });
}
function applyFusion() {
  clearTimeout(fusionTimer);
  if(!state.enhanced) return;
  updateFusion();histogram();clearDetection();
  setProgress('已更新 LAM 融合结果，可拖动分隔线对比。');
}
function adjust(e) {
  if(e.target.id==='tauL' && +$('#tauL').value>=+$('#tauH').value) $('#tauH').value=(+$('#tauL').value+.01).toFixed(2);
  if(e.target.id==='tauH' && +$('#tauL').value>=+$('#tauH').value) $('#tauL').value=(+$('#tauH').value-.01).toFixed(2);
  updateSliderLabels();
  clearTimeout(fusionTimer);
  fusionTimer=setTimeout(applyFusion,120);
}
function renderPage(key) {
  showPage(key);
  $('#sampleList').hidden=true;
  $('#choose').setAttribute('aria-expanded','false');
  const heading=pickingForDetection()?'.detect-panel .panel-heading':'.topline';
  $(heading).append($('.tools'));
}
function switchPage(key) {
  renderPage(key);
  history.replaceState(null,'','#'+key);
  if(!sampleLoaded && !busy && key==='enhance') sample('night-road.jpg');
}
drawWave();
tabs.forEach((tab,i)=>{
  tab.onclick=()=>switchPage(tab.dataset.pageTarget);
  tab.onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight'].includes(e.key)) return;
    const next=tabs[(i+(e.key==='ArrowLeft'?-1:1)+tabs.length)%tabs.length];
    next.focus();next.click();
  };
});
views.forEach(button=>button.onclick=()=>display(button.dataset.view));
compare.oninput=()=>{
  [$('#split'),$('#lamCanvas')].forEach(el=>el.getAnimations().forEach(a=>a.cancel()));
  setSplit();
};
$('#expand').onclick=()=>{
  const big=viewer.classList.toggle('big');
  $('#expand').title=big?'退出放大':'放大预览';
  $('#expand').setAttribute('aria-label',$('#expand').title);
  $('#expand').setAttribute('aria-pressed',String(big));
  for(const el of document.querySelectorAll('header,.topline,.inspector')) el.inert=big;
};
$('#choose').onclick=()=>{
  $('#sampleList').hidden=!$('#sampleList').hidden;
  $('#choose').setAttribute('aria-expanded',String(!$('#sampleList').hidden));
};
document.addEventListener('click',e=>{
  if(!e.target.closest('.samples') && !$('#sampleList').hidden) $('#choose').click();
});
document.addEventListener('keydown',e=>{
  if(e.key!=='Escape') return;
  if(viewer.classList.contains('big')) $('#expand').click();
  if(!$('#sampleList').hidden) $('#choose').click();
});
$('#help').onclick=()=>$('#guide').showModal();
$('#dismiss').onclick=()=>$('#guide').close();
for (const d of document.querySelectorAll('dialog')) d.onclick=e=>{if(e.target===d)d.close()};
$('#upload').onclick=()=>$('#fileInput').click();
$('#fileInput').onchange=e=>{
  const file=e.target.files[0];
  e.target.value='';
  if(file) job(()=>openImage(file));
};
$('#sampleButton').onclick=()=>sample('night-road.jpg');
$('#park').onclick=()=>sample('assets/example-lowlight.jpg');
for(const event of ['dragenter','dragover','dragleave','drop']) viewer.addEventListener(event,e=>{
  e.preventDefault();
  viewer.classList.toggle('dragging',!busy && ['dragover','dragenter'].includes(event));
  if(event==='drop') job(()=>openImage(e.dataTransfer.files[0]));
});
for(const el of document.querySelectorAll('.range input')) {
  el.oninput=adjust;el.onchange=applyFusion;
}
$('#enhanceButton').onclick=()=>job(enhance);
$('#downloadButton').onclick=downloadLam;
$('#resetButton').onclick=()=>{
  resetParameters();applyFusion();compare.value='48';setSplit();display('compare');
};
$('#confidence').oninput=updateSliderLabels;
async function compareDetections() {
  $('#detectNote').textContent='正在比较原图、Multinex 与 LAM…';
  await runDetection();
  $('.detect-results').classList.remove('preview');
}
$('#detectButton').onclick=()=>job(compareDetections);
$('#detectResetButton').onclick=resetDetectionPage;
$('#analysisLoadButton').onclick=()=>loadAnalysis().catch(showError);
$('#analysisDownloadButton').onclick=downloadAnalysis;
$('#analysisResetButton').onclick=resetAnalysisPage;
$('#analysisTag').onchange=e=>renderAnalysis(e.target.value);
document.addEventListener('click',e=>{
  if(!e.target.matches('.analysis-figure img,.result-card canvas')) return;
  $('#zoom img').src=e.target.src || e.target.toDataURL();
  $('#zoom img').alt=e.target.alt || e.target.parentElement.innerText;
  $('#zoom').showModal();
});
function openVideo(file) {
  if(!file) return;
  job(async()=>{
    try { await loadVideoFile(file); }
    catch(error) { resetVideoPage(); throw error; }
  });
}
$('#videoInput').onchange=e=>openVideo(e.target.files[0]);
const videoDrop=$('#videoDrop');
for (const event of ['dragover','dragleave','drop']) videoDrop.addEventListener(event,e=>{
  e.preventDefault();
  videoDrop.classList.toggle('over',!busy && event==='dragover');
  if(event==='drop') openVideo(e.dataTransfer.files[0]);
});
$('#videoRunButton').onclick=()=>job(async()=>{
  $('#videoSource').controls=false;
  try { await runVideo(); } finally { $('#videoSource').controls=true; }
});
$('#videoResetButton').onclick=resetVideoPage;
$('#videoDownloadButton').onclick=()=>{
  if(!state.videoOutputUrl) return;
  const link=document.createElement('a');
  link.download='nightvision-x-video.webm';link.href=state.videoOutputUrl;link.click();
};
$('#detectNote').dataset.hint=$('#detectNote').textContent;
updateSliderLabels();display('original');clearDetection();setSplit();
const initial=location.hash.slice(1);
renderPage(initial);
if(!$('.workspace').classList.contains('is-hidden')) sample('night-road.jpg');
