importScripts('engine.js');
onmessage=e=>{try{const{data,base,noise,seed,runs,costBps}=e.data,results=[];for(let i=0;i<runs;i++){results.push(Engine.simulate(data,{base,noise,seed:seed+i,costBps}).metrics);if(i%25===0)postMessage({progress:i/runs})}postMessage({results})}catch(error){postMessage({error:error.message})}};
