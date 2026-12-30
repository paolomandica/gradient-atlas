const assert=require('node:assert/strict')
const katex=require('../assets/katex.min.js')
const {execFileSync}=require('node:child_process')
global.window={course:{}}
for(const name of ['foundations','alignment','evaluation','models']) require('../'+name+'.js')
const {course,models}=window
const links=new Set()
function checkSource(source){
  assert.equal(new URL(source).protocol,'https:')
  links.add(source)
}
const snippets=[]
for(let c=1;c<=13;c++){
  const {lessons,lab}=course[c]
  assert.equal(typeof lab.render,'function')
  for(const l of lessons){
    assert.ok(l.name&&l.question&&l.feedback&&l.code&&l.body&&l.math)
    assert.ok(Number.isInteger(l.answer)&&l.options[l.answer])
    katex.renderToString(l.math,{throwOnError:true,displayMode:true})
    checkSource(l.source)
    snippets.push(l.code)
  }
}
execFileSync('python3',['-c','import json,sys,ast\nfor snippet in json.loads(sys.argv[1]): ast.parse(snippet)',JSON.stringify(snippets)],{stdio:'inherit'})
for(const m of models){
  assert.ok(m.summary&&m.stages.length)
  for(const s of m.stages){
    assert.ok(['Confirmed','Partial','Undisclosed'].includes(s.status))
    checkSource(s.source)
  }
}
console.log(snippets.length,'lessons,',models.length,'profiles,',links.size,'distinct source URLs. Syntax and structure checks passed.')
