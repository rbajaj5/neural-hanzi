// Local specimen only. npm install playwright, or pass its module directory as argv[2].
const {chromium}=require(process.argv[2] || 'playwright');
const report=require('./report.json');
const assert=require('node:assert/strict');
(async()=>{
  const browser=await chromium.launch({channel:'msedge',headless:true});
  try {
    const p=await browser.newPage({viewport:{width:1320,height:1020}});
    await p.setContent(`<!doctype html><meta charset=utf-8><style>
      *{box-sizing:border-box}body{margin:0;color:#142b38;font-family:'Segoe UI',sans-serif;padding:40px 56px}
      h1{font-size:46px;margin:12px 0 4px}header{font-size:21px;color:#076859;font-weight:650}
      p{font-size:24px;margin:0 0 30px;color:#445363}
      main{display:grid;grid-template-columns:repeat(4,1fr);gap:22px 18px}
      article{height:298px;background:#eef5f5;padding:17px 8px;text-align:center;border-top:5px solid #108777}
      article:last-child,article:nth-child(7){background:#fff1de;border-color:#b05b1a}
      h2{font-size:22px;margin:0;height:32px}
      span{display:block;font:18px Consolas;color:#495865}
      section{height:165px;display:flex;justify-content:center;align-items:center}
      b{font:60px Arial,sans-serif}
      b[lang="vi-Hani"]{font-family:'Microsoft YaHei'}
      .v{writing-mode:vertical-lr;font:53px 'Mongolian Baiti';white-space:nowrap}
      strong{font-size:22px}footer{margin-top:31px;line-height:1.5;font-size:21px;color:#334758}
    </style>
    <header>NEURAL HANZI   /   QUEUE TEST   01</header>
    <h1>Can the agent identify water?</h1>
    <p>Eight written forms. Only the listed senses are used in this exercise.</p>
    <main></main><footer></footer>`);
    await p.evaluate(r=>{
      for(const [tag,label,word,...gloss] of r.entries){
        const a=document.createElement('article');
        a.innerHTML='<h2></h2><span></span><section><b></b></section><strong></strong>';
        a.querySelector('h2').textContent=label;
        a.querySelector('span').textContent=tag;
        const b=a.querySelector('b');
        b.lang=tag;b.textContent=word;
        if(tag.endsWith('Mong'))b.className='v';
        if(tag==='ug-Arab')b.dir='rtl';
        a.querySelector('strong').textContent=gloss.join(' / ');
        document.querySelector('main').appendChild(a);
      }
      document.querySelector('footer').textContent=
        'No explicit sense? Ask for clarification on the three ambiguous entries. A river is not a water delivery. '+
        'Even a correct word cannot authorize an old task version or a different agent.';
    },report);
    await p.evaluate(()=>document.fonts.ready);
    const bounds=await p.locator('b').evaluateAll(nodes=>nodes.map(n=>{
      const b=n.getBoundingClientRect(), a=n.parentElement.getBoundingClientRect();
      return b.width>0 && b.height>0 && b.top>=a.top && b.bottom<=a.bottom && b.left>=a.left && b.right<=a.right;
    }));
    assert.equal(bounds.length,8);assert.ok(bounds.every(Boolean));
    await p.screenshot({path:'specimen.png',fullPage:true});
    console.log('Eight specimens in bounds');
  } finally {await browser.close()}
})();
