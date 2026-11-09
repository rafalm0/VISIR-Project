/* Sidebar scroll-spy: highlights the #nav-list entry for the section you
   are reading. Extracted verbatim from the manual page. */
(function(){
  var links=[].slice.call(document.querySelectorAll('#nav-list a'));
  var heads=links.map(function(a){
    return document.getElementById(a.getAttribute('href').slice(1));
  });
  function sync(){
    var y=window.scrollY+90,cur=0;
    for(var i=0;i<heads.length;i++){
      if(heads[i]&&heads[i].offsetTop<=y){cur=i;}
    }
    links.forEach(function(a,i){a.classList.toggle('active',i===cur);});
  }
  window.addEventListener('scroll',sync,{passive:true});
  window.addEventListener('resize',sync);
  sync();
})();
