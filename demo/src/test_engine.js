const E = require('./engine.js');
const f = x => x.toFixed(4);
// Two-checker closed forms (Theorem 2): own grading, behavioural w=0.5, rho=0.6, k=1
let p = {rho:0.6,w:0.5,bayes:false,k1:1,k2:1,c:0.3,a1:1,a2:1,lam:0.5};
let s = E.summary2(p);
console.log('Thm2 tau2', f(s.t2), 'closed', f(Math.sqrt(1-0.6*0.5*1.5)), 'tau1', f(s.t1));
// Bayes, rho=1, equal costs => tau2 = 0
s = E.summary2({...p, bayes:true, rho:1}); console.log('Bayes rho=1 tau2', f(s.t2));
// Bayes closed-form rho* (Thm 5): lam=0.5 => s=1/sqrt(.5)-1
const lam=0.5, ss=1/Math.sqrt(lam)-1, rhoStar=(1-ss*ss)/(1-lam*ss*ss);
let d = E.designerCurve({...p, bayes:true, lam}, 201); console.log('rho* numeric', f(d.best.rho), 'closed', f(rhoStar), 'W', f(d.best.W), 'Wfb', f(0.3+2*Math.sqrt(lam)));
// team reward, kappa2=1.5, w=.5: rho=0 lazy, rho=1 -> (w/sqrt k1, (1-w)/sqrt k2)
s = E.summary2({...p, a1:0,a2:0,k2:1.5,rho:0}); console.log('team blind', f(s.t1), f(s.t2));
s = E.summary2({...p, a1:0,a2:0,k2:1.5,rho:1}); console.log('team shown', f(s.t1), f(s.t2), 'theory', f(0.5), f(0.5/Math.sqrt(1.5)));
// panel
const T = a => a.reduce((x,y)=>x+y,0);
for (const N of [2,3,5]) for (const al of [0,0.25,1]) {
  const t = E.panelEquilibrium(Array(N).fill(al), Array(N).fill(1));
  console.log('panel N',N,'alpha',al,'T',f(T(t)),'theory',f(Math.sqrt(N*N*al+1-al)));
}
console.log('unequal team', E.panelEquilibrium([0,0,0],[1,1.5,2]).map(f));
console.log('chain a=.25 N5', E.chainEquilibrium(Array(5).fill(0.25),1).map(f));
// episodes: empirical MSE vs theory
p = {rho:0.6,w:0.5,bayes:false,k1:1,k2:1,c:0.3,a1:1,a2:1,lam:0.5}; s = E.summary2(p);
const r = E.rng(1), g = E.gaussFactory(r); let se=0, acc=0; const n=200000;
for (let i=0;i<n;i++){ const e=E.playRound(p,s.t1,s.t2,r,g); se+=e.err*e.err; acc+=e.correct; }
console.log('MSE emp', f(se/n), 'theory', f(s.pipe), 'acc', f(acc/n));
