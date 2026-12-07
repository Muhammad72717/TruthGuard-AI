const titleInput=document.getElementById("title");
const articleInput=document.getElementById("article");
const count=document.getElementById("char-count");
const button=document.getElementById("analyse");
[titleInput,articleInput].forEach(el=>el.addEventListener("input",()=>count.textContent=(titleInput.value.length+articleInput.value.length)+" characters"));
button.addEventListener("click",async()=>{
  const error=document.getElementById("error"),empty=document.getElementById("empty"),results=document.getElementById("results");
  error.classList.add("hidden");button.disabled=true;button.textContent="Analysing…";
  try{
    const response=await fetch("/api/analyze",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({title:titleInput.value,text:articleInput.value})});
    const data=await response.json();if(!response.ok)throw new Error(data.error||"Analysis failed.");
    empty.classList.add("hidden");results.classList.remove("hidden");
    document.getElementById("prediction").textContent=data.label;
    document.getElementById("score").textContent=data.model_score+"%";
    document.getElementById("real-score").textContent=data.probability_real+"%";
    document.getElementById("fake-score").textContent=data.probability_fake+"%";
    document.getElementById("real-bar").style.width=data.probability_real+"%";
    document.getElementById("fake-bar").style.width=data.probability_fake+"%";
    document.getElementById("result-banner").classList.toggle("fake-result",data.label==="FAKE");
    const tokens=document.getElementById("tokens");tokens.innerHTML="";
    data.token_impacts.forEach(t=>{const el=document.createElement("span");el.className="token "+(t.impact>0?"negative":"");el.textContent=t.word+" ("+(t.impact>0?"+":"")+t.impact+")";tokens.appendChild(el)});
    const features=document.getElementById("features");features.innerHTML="";
    data.features.forEach(f=>{const el=document.createElement("div");el.className="feature";const n=document.createElement("span"),v=document.createElement("b");n.textContent=f.name.replaceAll("_"," ");v.textContent=f.value;n.appendChild(v);el.appendChild(n);features.appendChild(el)});
    document.getElementById("warning").textContent=data.warning;
  }catch(e){error.textContent=e.message;error.classList.remove("hidden")}
  finally{button.disabled=false;button.innerHTML='Analyse article <span>↗</span>'}
});
