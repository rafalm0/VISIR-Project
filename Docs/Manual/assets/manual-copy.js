/* copy-to-clipboard for console commands: <code class="cmd"> inline, and every
   <pre class="code"> block (one button per line + "Copy all").
   Extracted verbatim from the manual page. */
(function(){
  var SVG='<svg viewBox="0 0 16 16" width="1em" height="1em" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">',
      ICON_COPY=SVG+'<rect x="5.6" y="5.6" width="8.9" height="8.9" rx="1.6"/><path d="M10.6 3.9V3A1.5 1.5 0 0 0 9.1 1.5H3A1.5 1.5 0 0 0 1.5 3v6.1A1.5 1.5 0 0 0 3 10.6h.9"/></svg>',
      ICON_OK=SVG+'<path d="M2.8 8.4 6.2 11.8 13.2 4.4"/></svg>',
      ICON_ERR=SVG+'<path d="M4 4l8 8M12 4l-8 8"/></svg>';

  /* execCommand path: needed because the manual is normally opened over file://,
     where navigator.clipboard is unavailable in several browsers. It clobbers the
     current selection, so put back whatever the reader had selected. */
  function legacyCopy(text){
    var sel=window.getSelection(),saved=[],i;
    if(sel){for(i=0;i<sel.rangeCount;i++){saved.push(sel.getRangeAt(i));}}
    var ta=document.createElement('textarea');
    ta.value=text;
    ta.setAttribute('readonly','');
    ta.style.cssText='position:fixed;top:0;left:-9999px;opacity:0';
    document.body.appendChild(ta);
    ta.select();
    ta.setSelectionRange(0,text.length);
    var ok=false;
    try{ok=document.execCommand('copy');}catch(e){ok=false;}
    document.body.removeChild(ta);
    if(sel){
      sel.removeAllRanges();
      for(i=0;i<saved.length;i++){sel.addRange(saved[i]);}
    }
    return ok;
  }

  function copy(text,done){
    if(navigator.clipboard&&navigator.clipboard.writeText){
      navigator.clipboard.writeText(text).then(function(){done(true);},
                                              function(){done(legacyCopy(text));});
    }else{
      done(legacyCopy(text));
    }
  }

  function label(btn,txt){
    btn.setAttribute('aria-label',txt);
    btn.title=txt;
  }

  function flash(btn,ok){
    var isText=btn.className.indexOf('copyall')>-1,
        base=btn.getAttribute('data-label');
    if(btn.resetTimer){clearTimeout(btn.resetTimer);}
    if(isText){btn.textContent=ok?'Copied':'Copy failed';}
    else{btn.innerHTML=ok?ICON_OK:ICON_ERR;}
    btn.classList.remove('copied','failed');
    btn.classList.add(ok?'copied':'failed');
    label(btn,ok?'Copied':'Copy failed');
    btn.resetTimer=setTimeout(function(){
      btn.classList.remove('copied','failed');
      if(isText){btn.textContent=base;}else{btn.innerHTML=ICON_COPY;}
      label(btn,base);
    },1400);
  }

  function mkBtn(cls,name,getText){
    var b=document.createElement('button');
    b.type='button';
    b.className=cls;
    b.setAttribute('data-label',name);
    label(b,name);
    if(cls.indexOf('copyall')>-1){b.textContent=name;}else{b.innerHTML=ICON_COPY;}
    b.addEventListener('click',function(ev){
      ev.preventDefault();
      ev.stopPropagation();
      copy(getText(),function(ok){flash(b,ok);});
    });
    return b;
  }

  /* the blocks are indented in the source for HTML readability; that indentation
     must not reach the clipboard */
  function dedent(text){
    var lines=text.replace(/\t/g,'    ').replace(/\r/g,'').split('\n'),pad=Infinity;
    while(lines.length&&!lines[0].trim()){lines.shift();}
    while(lines.length&&!lines[lines.length-1].trim()){lines.pop();}
    lines.forEach(function(l){
      if(l.trim()){pad=Math.min(pad,l.match(/^ */)[0].length);}
    });
    if(!isFinite(pad)){pad=0;}
    return lines.map(function(l){return l.slice(pad);});
  }

  /* drop a trailing " # ..." annotation, but only when the # is outside quotes,
     so a command carrying a # in a path or a string survives intact */
  function stripComment(line){
    var quote=0,c;
    for(var i=0;i<line.length;i++){
      c=line.charAt(i);
      if(quote){if(c===quote){quote=0;}continue;}
      if(c==='"'||c==="'"){quote=c;continue;}
      if(c==='#'&&i>0&&/\s/.test(line.charAt(i-1))){return line.slice(0,i).trim();}
    }
    return line.trim();
  }

  [].forEach.call(document.querySelectorAll('code.cmd'),function(code){
    var text=code.textContent.trim(),
        btn=mkBtn('copybtn','Copy command',function(){return text;});
    code.appendChild(btn);
    code.addEventListener('click',function(){
      var sel=window.getSelection();
      if(sel&&sel.toString()){return;}   /* let a drag-selection stand */
      copy(text,function(ok){flash(btn,ok);});
    });
  });

  [].forEach.call(document.querySelectorAll('pre.code'),function(pre){
    var lines=dedent(pre.textContent);
    if(!lines.length){return;}

    var wrap=document.createElement('div');
    wrap.className='codewrap';
    pre.parentNode.insertBefore(wrap,pre);

    var bar=document.createElement('div');
    bar.className='codebar';
    bar.appendChild(mkBtn('copyall','Copy all',function(){return lines.join('\n');}));
    wrap.appendChild(bar);
    wrap.appendChild(pre);

    pre.textContent='';
    lines.forEach(function(line){
      var row=document.createElement('span'),txt=document.createElement('span');
      row.className='cmd-line';
      txt.textContent=line||' ';
      row.appendChild(txt);
      if(line.trim()){
        var cmd=stripComment(line);
        row.appendChild(mkBtn('copybtn','Copy this line',function(){return cmd;}));
      }
      pre.appendChild(row);
    });
  });
})();
