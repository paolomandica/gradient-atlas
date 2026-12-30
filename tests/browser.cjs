// Run with Node and playwright-core. No dependencies are required to view the course.
const { chromium } = require('playwright-core')
const { pathToFileURL } = require('node:url')
const path = require('node:path')
const assert = require('node:assert/strict')
async function run(){
 const browser=await chromium.launch({executablePath:process.env.CHROME || undefined})
 try {
  const page=await browser.newPage({reducedMotion:'reduce'})
  const errors=[]
  page.on('pageerror',err=>errors.push(String(err)))
  page.on('requestfailed',r=>errors.push(r.url()))
  await page.goto(pathToFileURL(path.resolve(__dirname,'../index.html')).href)
  const ids=await page.evaluate(()=>methods.map(m=>m.id))
  const go=async id=>{
    await page.evaluate(id=>{history.replaceState(null,'','#'+id);render()},id)
  }
  for(const width of [1440,360]){
    await page.setViewportSize({width,height:840})
    for(const id of ['home','library','models','saved',...ids]){
      await go(id)
      const problems=await page.evaluate(()=>{
        const issues=[]
        if(document.querySelector('#lab')){
          document.querySelectorAll('details').forEach(el=>el.open=true)
          if(!document.querySelector('.katex')||document.querySelector('.katex-error'))issues.push('bad equation')
          if(!document.querySelector('pre code').textContent)issues.push('missing snippet')
          if(/NaN|Infinity/.test(document.querySelector('#lab').innerText))issues.push('invalid value')
          document.querySelector('#reset').click()
          document.querySelector('.steps button:last-child').click()
          document.querySelector('.term')?.click()
        }
        if(document.documentElement.scrollWidth>innerWidth)issues.push('overflow')
        return issues
      })
      if(problems.length)errors.push([width,id,problems])
    }
  }
  await go('1/0')
  const lab=()=>page.locator('#lab').innerText()
  assert.match(await lab(),/1\.349/)
  await page.locator('#lab input').first().fill('5')
  assert.match(await lab(),/0\.051/)
  await page.locator('.choice').nth(1).click()
  await page.locator('.save').click()
  await page.reload()
  assert.equal(await page.locator('.correct').count(),1)
  assert.equal(await page.locator('.save').getAttribute('aria-pressed'),'true')
  await page.keyboard.press('Control+k')
  await page.locator('dialog input').fill('GRPO')
  await page.keyboard.press('Enter')
  await page.waitForURL(/#10\/0/,{timeout:2000})
  await page.waitForSelector('[data-grade]')
  assert.match(await lab(),/A = \+1\.000/)
  assert.match(await lab(),/A = -1\.000/)
  for(const i of [1,3])await page.selectOption('[data-grade="'+i+'"]','1')
  assert.match(await lab(),/All grades tie/)
  for(let i=0;i<5;i++){
    await page.selectOption('[name=method]',String(i))
    assert.doesNotMatch(await lab(),/NaN|Infinity/)
  }
  await go('7/0')
  const mask=page.locator('[data-panel] button')
  await mask.nth(6).click();await mask.nth(7).click()
  assert.match(await lab(),/Undefined/)
  await go('8/2')
  await page.locator('[name=w]').fill('-5')
  assert.match(await lab(),/0\.693/)
  await go('9/4')
  assert.match(await lab(),/\+1\.200/)
  await page.locator('[data-act="2"]').click()
  await page.locator('[name=p]').fill('0.4')
  assert.match(await lab(),/KL\s+0\.000/)
  await go('models')
  await page.selectOption('#second','2')
  assert.equal(await page.locator('.compare article').count(),2)
  await go('home')
  await page.click('#builder')
  assert.match(await page.innerText('#recipe'),/Base → SFT → RL/)
  assert.deepEqual(errors,[])
  console.log('Verified',ids.length,'lessons, desktop and mobile layouts, navigation, persistence and numerical examples.')
 }finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1})
