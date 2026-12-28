import AppKit
let path=CommandLine.arguments[1]
let dir=URL(fileURLWithPath:path)
try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:true)
func color(_ r:CGFloat,_ g:CGFloat,_ b:CGFloat)->NSColor {NSColor(srgbRed:r/255,green:g/255,blue:b/255,alpha:1)}
let a=color(137,232,209),white=color(236,248,246)
for n in [16,32,128,256,512] {
    for scale in [1,2] {
        let k=CGFloat(n*scale)
        let rep=NSBitmapImageRep(bitmapDataPlanes:nil,pixelsWide:n*scale,pixelsHigh:n*scale,bitsPerSample:8,samplesPerPixel:4,hasAlpha:true,isPlanar:false,colorSpaceName:.deviceRGB,bytesPerRow:0,bitsPerPixel:0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current=NSGraphicsContext(bitmapImageRep:rep)
        let ctx=NSGraphicsContext.current!.cgContext
        ctx.scaleBy(x:k/1024,y:k/1024)
        let shape=NSBezierPath(roundedRect:NSRect(x:58,y:58,width:908,height:908),xRadius:208,yRadius:208)
        NSGradient(starting:color(12,22,31),ending:color(47,76,84))!.draw(in:shape,angle:100)
        let ring=NSBezierPath(ovalIn:NSRect(x:204,y:204,width:616,height:616))
        ring.lineWidth=13;color(104,148,152).setStroke();ring.stroke()
        func facet(_ x:NSPoint,_ y:NSPoint,_ z:NSPoint,_ c:NSColor){
            let b=NSBezierPath();b.move(to:x);b.line(to:y);b.line(to:z);b.close();c.setFill();b.fill()
        }
        let peak=NSPoint(x:615,y:902),mid=NSPoint(x:521,y:469)
        facet(NSPoint(x:145,y:211),peak,mid,a)
        facet(peak,NSPoint(x:822,y:166),mid,white)
        facet(NSPoint(x:368,y:270),NSPoint(x:504,y:406),NSPoint(x:592,y:257),a)
        NSGraphicsContext.restoreGraphicsState()
        let filename="icon_\(n)x\(n)"+(scale==2 ? "@2x":"")+".png"
        try rep.representation(using:.png,properties:[:])!.write(to:dir.appendingPathComponent(filename))
    }
}
