(function(root){
'use strict';
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const sd=a=>{let m=mean(a);return Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/(a.length-1))};
function rng(seed){let a=seed>>>0;return()=>{a+=0x6D2B79F5;let t=Math.imul(a^a>>>15,1|a);t^=t+Math.imul(t^t>>>7,61|t);return((t^t>>>14)>>>0)/4294967296}}
function normal(random){return Math.sqrt(-2*Math.log(Math.max(1e-12,random())))*Math.cos(2*Math.PI*random())}
function weights(d,{base='forecast',accuracy=0,noise=0,seed=42}={}){const random=rng(seed);return d.schedule.map((_,k)=>{if(base==='equal_weight')return d.tickers.map(()=>1/d.tickers.length);const a=d.vols[base][k].map((v,j)=>1/(Math.exp((1-accuracy)*Math.log(v)+accuracy*Math.log(d.vols.oracle[k][j])+noise*normal(random))));const sum=a.reduce((s,v)=>s+v,0);return a.map(x=>x/sum)})}
function simulate(d,options={}){const targets=weights(d,options),rate=(options.costBps??5)/10000,exec=new Map(d.schedule.map((x,i)=>[x.execution_date,i]));let w=d.tickers.map(()=>0),value=1,turn=0,peak=1;const values=[],dailyWeights=[],drawdowns=[],turnovers=[];
for(let i=0;i<d.dates.length;i++){if(i){const a=w.map((x,j)=>x*(1+d.returns[i][j])),sum=a.reduce((s,v)=>s+v,0);value*=sum;w=a.map(x=>x/sum)}
let t=0;if(exec.has(d.dates[i])){const target=targets[exec.get(d.dates[i])];let lo=0,hi=1;for(let b=0;b<50;b++){let q=(lo+hi)/2;let cost=rate*target.reduce((s,x,j)=>s+Math.abs((1-q)*x-w[j]),0);if(q>cost)hi=q;else lo=q}const q=rate?(lo+hi)/2:0;t=target.reduce((s,x,j)=>s+Math.abs((1-q)*x-w[j]),0)/2;if(i===0)t=0;value*=1-q;w=target.slice();turn+=t}
values.push(value);dailyWeights.push(w.slice());peak=Math.max(peak,value);drawdowns.push(value/peak-1);turnovers.push(t)}
const ret=values.slice(1).map((x,i)=>x/(i?values[i]:1)-1),excess=ret.map((x,i)=>x-d.riskFree[i+1]),n=ret.length;
return{values,dailyWeights,drawdowns,targets,turnovers,metrics:{total:values.at(-1)-1,cagr:values.at(-1)**(252/n)-1,vol:sd(ret)*Math.sqrt(252),sharpe:mean(excess)/sd(excess)*Math.sqrt(252),drawdown:Math.min(...drawdowns),turnover:turn*252/n}}}
function rmse(d,o){const t=weights(d,o);let sum=0,n=0;for(let k=0;k<d.schedule.length;k++)for(let j=0;j<d.tickers.length;j++){const pred=Math.exp((1-(o.accuracy||0))*Math.log(d.vols[o.base||'forecast'][k][j])+(o.accuracy||0)*Math.log(d.vols.oracle[k][j]));sum+=(pred-d.vols.oracle[k][j])**2;n++}return Math.sqrt(sum/n)}
const api={simulate,weights,rng,rmse};if(typeof module!=='undefined')module.exports=api;else root.Engine=api;
})(globalThis);
