import Foundation
import CoreImage
import CoreImage.CIFilterBuiltins
import ImageIO

let input = URL(fileURLWithPath: CommandLine.arguments[1])
let output = URL(fileURLWithPath: CommandLine.arguments[2])
let limit = Double(CommandLine.arguments[3])!
let raw = CommandLine.arguments[4] == "raw"
let space = CGColorSpace(name: CGColorSpace.sRGB)!
var image: CIImage?
if raw, let filter = CIRAWFilter(imageURL: input) { image = filter.outputImage }
if !raw {image = CIImage(contentsOf:input,options:[.applyOrientationProperty:true])}
guard let img = image else {exit(2)}
let w = img.extent.width, h = img.extent.height
print(Int(w),Int(h))
let target: CIImage
if limit > 0 && max(w,h) > limit {
    let k = limit / max(w,h)
    let f = CIFilter.lanczosScaleTransform()
    f.inputImage=img; f.scale=Float(k);f.aspectRatio=1
    target=f.outputImage!.cropped(to:CGRect(x:0,y:0,width:(k*w).rounded(),height:(k*h).rounded()))
} else {target = img}
let ctx=CIContext()
try ctx.writeTIFFRepresentation(of:target, to:output, format:.RGBA16, colorSpace:space)
