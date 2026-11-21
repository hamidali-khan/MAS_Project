const E = require('./engine.js');
const f = x => x.toFixed(3);
function run(name, L, report){ const t0=Date.now(); while(!L.step(50)); console.log(name, report(L.mu), (Date.now()-t0)+'ms'); }
const ex = mu => mu.map(Math.exp);
const T = a => a.reduce((x,y)=>x+y,0);
for (const [al,B,U] of [[0,4096,2000],[0.25,4096,2000],[1,4096,2000]]) {
  run('panel N5 a='+al+' B'+B+' U'+U, E.panelLearner({alpha:Array(5).fill(al),kappa:Array(5).fill(1),c:0.3,seed:3,updates:U,B}), mu=>'T='+f(T(ex(mu)))+' '+ex(mu).map(f).join(','));
}
run('panel designer a*=.0417 N5', E.panelLearner({alpha:Array(5).fill(0.0417),kappa:Array(5).fill(1),c:0.3,seed:3,updates:2000,B:4096}), mu=>'T='+f(T(ex(mu))));
run('panel unequal team', E.panelLearner({alpha:[0,0,0],kappa:[1,1.5,2],c:0.3,seed:3,updates:2000,B:4096}), mu=>ex(mu).map(f).join(','));
run('chain a=.25 N5', E.chainLearner({alpha:Array(5).fill(0.25),kappa:Array(5).fill(1),c:0.3,seed:3,updates:2000,B:4096}), mu=>{const tg=ex(mu);let S=0;return tg.map(t=>{const x=Math.max(0,t-S);S+=x;return f(x);}).join(',')+' targets '+tg.map(f).join(',');});
run('defer own', E.deferenceLearner({k1:1,k2:1,c:0.3,lam:0.5,mode:'own',seed:3,updates:2000,B:4096}), mu=>'t1 '+f(Math.exp(mu[0]))+' t2 '+f(Math.exp(mu[1]))+' w '+f(1/(1+Math.exp(-mu[2]))));
run('defer pipe', E.deferenceLearner({k1:1,k2:1,c:0.3,lam:0.5,mode:'pipeline',seed:3,updates:2000,B:4096}), mu=>'t1 '+f(Math.exp(mu[0]))+' t2 '+f(Math.exp(mu[1]))+' T '+f(Math.exp(mu[0])+Math.exp(mu[1]))+' w '+f(1/(1+Math.exp(-mu[2]))));
