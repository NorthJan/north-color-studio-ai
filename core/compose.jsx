#target photoshop
(function(){
var src=new File($.fileName).parent.fsName+"/";
var old=app.displayDialogs, original=app.documents.length?app.activeDocument:null, main=null, temp=null;
var names=["原片","基础影调","环境与地面","冷暖分色","车身与部件","电影质感"];
try{
app.displayDialogs=DialogModes.NO;
main=app.open(new File(src+"0.tif"));
for(var n=1;n<6;n++){
  temp=app.open(new File(src+n+".tif"));
  var layer=temp.activeLayer.duplicate(main,ElementPlacement.PLACEATBEGINNING);
  temp.close(SaveOptions.DONOTSAVECHANGES);temp=null;
  app.activeDocument=main; main.activeLayer=layer;
  layer.name="0"+n+"  "+names[n];layer.blendMode=BlendMode.LINEARLIGHT;
}
var matte=main.channels.add();matte.name="完整画幅";main.selection.selectAll();main.selection.store(matte,SelectionType.REPLACE);main.selection.deselect();main.activeChannels=main.componentChannels;
var keys=["car","wheel","paint","glass","light"],labels=["汽车主体","轮毂","车漆","玻璃","车灯"];
for(var j=0;j<keys.length;j++){
  var f=new File(src+keys[j]+".png");
  if(!f.exists)continue;
  temp=app.open(f);temp.bitsPerChannel=BitsPerChannelType.SIXTEEN;
  var ch=temp.channels[0].duplicate(main);
  temp.close(SaveOptions.DONOTSAVECHANGES);temp=null;
  app.activeDocument=main;
  main.channels[main.channels.length-1].name=labels[j];main.activeChannels=main.componentChannels;
}
for(var i=0;i<6;i++){
  for(var k=0;k<5;k++)main.layers[k].visible=(5-k)<=i;
  main.layerComps.add("0"+i+"  "+names[i],"North Color Studio AI",false,false,true);
}
var opt=new PhotoshopSaveOptions();opt.alphaChannels=true;opt.layers=true;opt.embedColorProfile=true;opt.maximizeCompatibility=true;
main.saveAs(new File(src+"North.psd"),opt,true,Extension.LOWERCASE);
return "OK "+main.layers.length+" "+main.channels.length;
}catch(e){return "ERROR "+e.line+" "+e;}
finally{
if(temp)temp.close(SaveOptions.DONOTSAVECHANGES);
if(main)main.close(SaveOptions.DONOTSAVECHANGES);
if(original)app.activeDocument=original;
app.displayDialogs=old;
}
})()
