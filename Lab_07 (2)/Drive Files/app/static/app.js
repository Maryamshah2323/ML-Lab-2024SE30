const $=id=>document.getElementById(id);
const selectMap={Brand:"Brand",Model:"Model",Condition:"Condition",Fuel:"Fuel",Registered_City:"Registered City",Transaction_Type:"Transaction Type"};
function fillSelect(id,values){const el=$(id);el.innerHTML="";(values||[]).forEach(v=>{const o=document.createElement("option");o.value=v;o.textContent=v;el.appendChild(o);});}
async function init(){
 try{
  const [opts,health]=await Promise.all([fetch("/options"),fetch("/health")]);
  if(!opts.ok||!health.ok)throw new Error("Backend is not responding. Please restart the application.");
  const data=await opts.json();const status=await health.json();
  if(!status.model_loaded)throw new Error("The trained model did not load. Please check the models folder.");
  for(const [id,key] of Object.entries(selectMap))fillSelect(id,data[key]);
  $("Year").min=data.Year.min;$("Year").max=data.Year.max;$("Year").value=Math.min(data.Year.max,2020);
  $("KMs_Driven").max=data["KMs Driven"].max;
  $("loading").hidden=true;$("carForm").hidden=false;
 }catch(e){$("loading").textContent=e.message;$("loading").classList.add("error");}
}
$("carForm").addEventListener("submit",async e=>{
 e.preventDefault();$("error").hidden=true;$("result").hidden=true;
 const btn=$("submitBtn");btn.disabled=true;btn.textContent="Calculating…";
 const payload={Brand:$("Brand").value,Model:$("Model").value,Condition:$("Condition").value,Fuel:$("Fuel").value,Registered_City:$("Registered_City").value,Transaction_Type:$("Transaction_Type").value,Year:Number($("Year").value),KMs_Driven:Number($("KMs_Driven").value)};
 try{
  const res=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
  const data=await res.json();if(!res.ok)throw new Error(data.detail||"Prediction request failed.");
  $("price").textContent=data.formatted_estimate;$("disclaimer").textContent=data.disclaimer;$("result").hidden=false;
 }catch(err){$("error").textContent=err.message+" Check that the server is running and try again.";$("error").hidden=false;}
 finally{btn.disabled=false;btn.innerHTML='Get price estimate <span>→</span>';}
});
init();
