import Foundation
import Vision
import CoreImage
import ImageIO

let input = URL(fileURLWithPath:CommandLine.arguments[1])
let dest = URL(fileURLWithPath:CommandLine.arguments[2])
let request = VNGenerateForegroundInstanceMaskRequest()
let handler = VNImageRequestHandler(url: input, options: [:])
do {
    try handler.perform([request])
    guard let result = request.results?.first, !result.allInstances.isEmpty else {exit(2)}
    let mask = try result.generateScaledMaskForImage(forInstances:result.allInstances, from:handler)
    let context = CIContext()
    try context.writePNGRepresentation(of: CIImage(cvPixelBuffer:mask),to:dest,format:.L8,colorSpace:CGColorSpaceCreateDeviceGray())
    print("instances",result.allInstances.count)
} catch {FileHandle.standardError.write(Data("\(error)".utf8));exit(1)}
