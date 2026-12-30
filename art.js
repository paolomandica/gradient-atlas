// Parametric sheets of points. Render once per size, then move with the pointer via CSS.
function drawWave(canvas) {
  const box=canvas.getBoundingClientRect(),ctx=canvas.getContext('2d')
  canvas.width=box.width*2;canvas.height=box.height*2
  ctx.scale(canvas.width/700,canvas.height/410)
  let seed=762
  const rand=()=>((seed=seed*16807%2147483647)/2147483647)
  ctx.globalCompositeOperation='lighter'
  for(let i=0;i<680;i++){
    const x=rand()*700,y=rand()*410,r=rand()**5*1.35+.3
    ctx.fillStyle='rgba(155,132,255,'+rand()*.65+')'
    ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill()
  }
  for(let j=0;j<=82;j++){
    const t=j/82
    const points=[]
    for(let i=0;i<195;i++){
      const x=i*3.65, u=x/700
      const y=213+Math.sin(7.7*u+.45+2.6*t)*42+Math.sin(11*u+1.6-2.7*t)*45+
         (t-.5)*(127+67*Math.cos(9*u+1.2))+31*Math.sin(5.5*u-1)+18*Math.cos(17*u+4*t)
      const light=Math.pow(Math.cos(t*Math.PI*2+u*5),4)
      const r=.55+light*.64+rand()**9*1.2
      points.push([x,y])
      const hue=247+39*Math.sin(3*u-1.6)+12*t
      ctx.fillStyle='hsla('+hue+',100%,'+(62+light*17)+'%,'+(.45+rand()*.43)+')'
      ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill()
      if(r>2){ctx.fillStyle='#8855ff18';ctx.beginPath();ctx.arc(x,y,r*3,0,Math.PI*2);ctx.fill()}
    }
    ctx.strokeStyle=j%13===0?'#b39cff90':'#956bff30'
    ctx.lineWidth=j%13===0?.85:.45
    ctx.beginPath();for(const p of points)ctx.lineTo(...p);ctx.stroke()
  }
}
function illustration(k){
  let s=''
  const line=(x,y,a,b,o=.6,d='')=>s+='<path d="M'+x+' '+y+' L'+a+' '+b+'" stroke="currentColor" opacity="'+o+'" stroke-dasharray="'+d+'"/>'
  const dot=(x,y,r=3,opacity=1)=>s+='<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="currentColor" opacity="'+opacity+'"/>'
  const ring=(x,y,rx,ry)=>s+='<ellipse cx="'+x+'" cy="'+y+'" rx="'+rx+'" ry="'+ry+'" stroke="currentColor" fill="none"/>'
  if(k===0){
    for(let i=0;i<4;i++){
      let y=58-11*i
      s+='<path d="M30 '+y+'l42 -19 42 19v4l-42 20-42 -20Z" fill="#191727" stroke="currentColor"/><path d="M30 '+y+'l42 -19 42 19-42 20Z" fill="url(#sheet)" stroke="currentColor"/>'
    }
    for(let i=-3;i<=3;i++)for(let j=-3;j<=3;j++)dot(72+5*(i+j),25+2.35*(i-j),.95,.8)
  } else if(k===1){
    const layers=[3,5,4,2].map((n,i)=>Array.from({length:n},(_,j)=>[26+i*30,42+15*(j-(n-1)/2)]))
    layers.slice(1).forEach((l,i)=>l.forEach(a=>layers[i].forEach(b=>line(...a,...b,.4))))
    layers.flat().forEach(([x,y])=>{dot(x,y,7,.14);dot(x,y,3.8)})
  } else if(k===2){
    for(let i=0;i<2;i++){
      const x=23+i*47,y=i?33:10
      s+='<rect x="'+x+'" y="'+y+'" width="56" height="42" rx="6" fill="#211e27" stroke="currentColor"/><rect x="'+x+'" y="'+y+'" width="56" height="42" rx="6" fill="currentColor" opacity=".1"/>'
      for(let j=0;j<3;j++)line(x+8,y+12+j*8,x+29-j*3,y+12+j*8,.65)
      s+='<path d="M'+(x+34)+' '+(y+19)+(i?'l9 9m-9 0 9-9':'l4 4 9-11')+'" stroke="currentColor" stroke-width="2.5" fill="none"/>'
    }
  } else {
    for(let i=0;i<4;i++)ring(70,44,9+i*9,8+i*8)
    dot(70,44,6)
    s+='<path d="M70 44L117 7m-17 13 3-12 15-6-3 11-2 2 13 1-13 9-14-2" stroke="currentColor" stroke-width="2" fill="#241929"/>'
  }
  return '<svg aria-hidden="true" viewBox="0 0 144 86"><defs><linearGradient id="sheet"><stop stop-color="currentColor" stop-opacity=".6"/><stop offset="1" stop-color="currentColor" stop-opacity=".12"/></linearGradient></defs>'+s+'</svg>'
}
