// A presence check only. Never request a library, develop the image or
// contact a verification service. A false result is not an authenticity test.
import Foundation
import Photos
@_cdecl("pemia_reference_image_present")
public func referenceImage(_ filename: UnsafePointer<CChar>) -> Int32 {
    guard #available(macOS 27.0, *) else { return 2 }
    return autoreleasepool {
        let source = URL(fileURLWithFileSystemRepresentation: filename, isDirectory: false, relativeTo: nil)
        let info = PHReferenceImageInfo(fileURL: source)
        return info.imageContainsReferenceImageData ? 1 : 0
    }
}
