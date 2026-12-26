// Versioned, file-backed PhotoKit worker. The writer protocol uses JSONL.
import Foundation
import Photos
import Darwin
import ImageIO
import UniformTypeIdentifiers
import AVFoundation
import CryptoKit

private struct ImportResource: Codable {
    let path: String
    let kind: String
    let originalFilename: String
    let blake3: String

    var photoType: PHAssetResourceType {
        get throws {
            switch kind {
            case "photo": return .photo
            case "video": return .video
            case "pairedVideo": return .pairedVideo
            case "alternatePhoto": return .alternatePhoto
            default: throw failure("Unsupported resource composition: \(kind)")
            }
        }
    }

    func creationOptions() throws -> PHAssetResourceCreationOptions {
        let options = PHAssetResourceCreationOptions()
        options.shouldMoveFile = false
        options.originalFilename = originalFilename
        let file = URL(fileURLWithPath: path)
        #if compiler(>=6.4)
        // This protocol has no signed reference relationship. Do not
        // silently import only the display resource or request verification.
        if #available(macOS 27.0, *), kind == "photo" || kind == "alternatePhoto",
           PHReferenceImageInfo(fileURL: file).imageContainsReferenceImageData {
            throw failure("Apple Reference Image requires its original and linked resources")
        }
        #endif
        let gifFile = file.pathExtension.lowercased() == "gif"
        let gifName = (originalFilename as NSString).pathExtension.lowercased() == "gif"
        let movFile = file.pathExtension.lowercased() == "mov"
        let movName = (originalFilename as NSString).pathExtension.lowercased() == "mov"
        if movFile || movName {
            guard movFile && movName, kind == "video" || kind == "pairedVideo" else {
                throw failure("MOV resource name and Photos resource type must agree")
            }
            options.uniformTypeIdentifier = UTType.quickTimeMovie.identifier
        }
        if gifFile || gifName {
            guard gifFile && gifName, kind == "photo" || kind == "alternatePhoto",
                  let image = CGImageSourceCreateWithURL(file as CFURL, nil),
                  CGImageSourceGetType(image) as String? == UTType.gif.identifier,
                  CGImageSourceGetCount(image) > 0 else {
                throw failure("GIF resource name, image data and Photos resource type must agree")
            }
            #if compiler(>=6.2)
            if #available(macOS 26.0, *) {
                options.contentType = .gif
                return options
            }
            #endif
            options.uniformTypeIdentifier = UTType.gif.identifier
        }
        return options
    }
}

private struct ImportAsset: Codable {
    let entryID: String
    let resources: [ImportResource]
    let albumIdentifier: String?

    func preparedOptions() throws -> [PHAssetResourceCreationOptions] {
        guard !resources.isEmpty, resources.count <= 4 else {
            throw failure("Asset requires 1...4 explicit original resources")
        }
        let kinds = Set(resources.map(\.kind))
        guard kinds.count == resources.count,
              kinds == ["video"] || (kinds.contains("photo") && !kinds.contains("video")) else {
            throw failure("Ambiguous or incomplete original resource composition")
        }
        let options = try resources.map { resource in
            _ = try resource.photoType
            guard resource.path.hasPrefix("/"), !resource.path.utf8.contains(0),
                  !resource.originalFilename.isEmpty, !resource.originalFilename.utf8.contains(0),
                  resource.blake3.utf8.count == 64,
                  resource.blake3.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }),
                  try FileManager.default.attributesOfItem(atPath: resource.path)[.type] as? FileAttributeType == .typeRegular else {
                throw failure("Invalid file-backed original resource")
            }
            return try resource.creationOptions()
        }
        if kinds.contains("pairedVideo") {
            guard resources.count == 2, let albumIdentifier, !albumIdentifier.isEmpty,
                  !albumIdentifier.utf8.contains(0),
                  let photo = resources.first(where: { $0.kind == "photo" }),
                  let movie = resources.first(where: { $0.kind == "pairedVideo" }),
                  (photo.path as NSString).pathExtension.lowercased() == "heic",
                  (photo.originalFilename as NSString).pathExtension.lowercased() == "heic",
                  (movie.path as NSString).pathExtension.lowercased() == "mov" else {
                throw failure("Live Photo requires one HEIC, one MOV and a destination album")
            }
            try checkLivePair(photo: URL(fileURLWithPath: photo.path), movie: URL(fileURLWithPath: movie.path))
        }
        return options
    }
}

private struct ImportRequest: Codable {
    let version: Int
    let operation: String
    let batchID: String
    let witnessIdentifiers: [String]?
    let assets: [ImportAsset]?
    let journalPath: String?
    let identifiers: [String]?
}

private func failure(_ message: String) -> NSError {
    NSError(domain: "MFB.PhotoKit", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
}

private func matchesLiveMovie(_ url: URL, identifier: UUID) async throws -> Bool {
    let movie = AVURLAsset(url: url, options: [
        AVURLAssetReferenceRestrictionsKey: AVAssetReferenceRestrictions.forbidAll.rawValue
    ])
    let ids = try await movie.load(.metadata).filter { $0.identifier == .quickTimeMetadataContentIdentifier }
    guard ids.count == 1, let value = try await ids[0].load(.stringValue),
          UUID(uuidString: value) == identifier, try await !movie.loadTracks(withMediaType: .video).isEmpty else {
        return false
    }
    let duration = try await movie.load(.duration)
    let stillTime = AVMetadataIdentifier(rawValue: "mdta/com.apple.quicktime.still-image-time")
    for track in try await movie.loadTracks(withMediaType: .metadata) {
        let reader = try AVAssetReader(asset: movie)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        guard reader.canAdd(output) else { return false }
        func inspect(_ group: AVTimedMetadataGroup) async throws -> Bool? {
            guard let item = group.items.first(where: { $0.identifier == stillTime }) else { return nil }
            let start = group.timeRange.start
            return try await item.load(.numberValue) != nil && start.isNumeric && duration.isNumeric
                && start >= .zero && start < duration
        }
        @available(macOS, deprecated: 27.0)
        func readLegacyGroups() async throws -> Bool? {
            reader.add(output)
            let groups = AVAssetReaderOutputMetadataAdaptor(assetReaderTrackOutput: output)
            guard reader.startReading() else { return false }
            while let group = groups.nextTimedMetadataGroup() {
                if let valid = try await inspect(group) { return valid }
            }
            return reader.status == .completed ? nil : false
        }
        #if compiler(>=6.2)
        if #available(macOS 26.0, *) {
            let groups = reader.outputMetadataProvider(for: output)
            try reader.start()
            while let group = try await groups.next() {
                if let valid = try await inspect(group) { return valid }
            }
        } else if let valid = try await readLegacyGroups() {
            return valid
        }
        #else
        if let valid = try await readLegacyGroups() { return valid }
        #endif
    }
    return false
}

private func checkLivePair(photo: URL, movie: URL) throws {
    guard let image = CGImageSourceCreateWithURL(photo as CFURL, nil),
          CGImageSourceGetType(image) as String? == UTType.heic.identifier,
          let properties = CGImageSourceCopyPropertiesAtIndex(image, CGImageSourceGetPrimaryImageIndex(image), nil) as? [String: Any],
          let maker = properties[kCGImagePropertyMakerAppleDictionary as String] as? [String: Any],
          let value = maker["17"] as? String, let identifier = UUID(uuidString: value) else {
        throw failure("Live Photo HEIC lacks a valid Apple content identifier")
    }
    let done = DispatchSemaphore(value: 0)
    var matched = false
    let task = Task.detached {
        defer { done.signal() }
        matched = (try? await matchesLiveMovie(movie, identifier: identifier)) == true
    }
    guard done.wait(timeout: .now() + 30) == .success else {
        task.cancel()
        throw failure("Live Photo metadata check timed out")
    }
    guard matched else { throw failure("Live Photo MOV lacks a matching identifier or timed still image") }
}

private struct LiveOriginal {
    let owner: String
    let type: PHAssetResourceType
    let read: (@escaping (Data) -> Void, @escaping (Error?) -> Void) -> PHAssetResourceDataRequestID

    func verifyBytes(at path: String) throws {
        let file = try FileHandle(forReadingFrom: URL(fileURLWithPath: path))
        let done = DispatchSemaphore(value: 0)
        var matched = true
        var received = false
        // PhotoKit delivers ordered chunks and completion on one serial queue.
        let token = read({ chunk in
            guard matched, !chunk.isEmpty else { return }
            received = true
            matched = (try? file.read(upToCount: chunk.count)) == chunk
        }, { error in
            do { matched = try matched && received && error == nil && file.read(upToCount: 1) == nil }
            catch { matched = false }
            done.signal()
        })
        guard done.wait(timeout: .now() + 240) == .success else {
            PHAssetResourceManager.default().cancelDataRequest(token)
            throw failure("Live Photo original verification timed out")
        }
        guard matched else { throw failure("Live Photo original unavailable or changed") }
    }
}

private func verifyLiveOriginals(_ originals: [LiveOriginal], identifier: String, sources: [ImportResource]) throws {
    guard originals.count == 2, originals.allSatisfy({ $0.owner == identifier }),
          sources.count == 2, Set(sources.map(\.kind)) == ["photo", "pairedVideo"] else {
        throw failure("Live Photo originals must belong to one asset")
    }
    for source in sources {
        let role = try source.photoType
        guard let original = originals.first(where: { $0.type == role }) else {
            throw failure("Live Photo original has the wrong resource type")
        }
        try original.verifyBytes(at: source.path)
    }
}

private func verifyLivePhoto(_ request: ImportRequest) throws -> String {
    guard let assets = request.assets, assets.count == 1, let expected = assets.first,
          !expected.entryID.isEmpty, let album = expected.albumIdentifier,
          expected.resources.contains(where: { $0.kind == "pairedVideo" }),
          let identifiers = request.identifiers, identifiers.count == 1, let id = identifiers.first,
          !id.isEmpty, !id.utf8.contains(0) else {
        throw failure("Verify exactly one imported Live Photo and its album")
    }
    _ = try expected.preparedOptions()
    try verifyWitness(request.witnessIdentifiers ?? [])
    let fetched = PHAsset.fetchAssets(withLocalIdentifiers: identifiers, options: nil)
    guard fetched.count == 1, let asset = fetched.firstObject, asset.localIdentifier == id,
          asset.mediaType == .image, asset.mediaSubtypes.contains(.photoLive) else {
        throw failure("Imported asset is not a visible Live Photo")
    }
    let albums = PHAssetCollection.fetchAssetCollectionsContaining(asset, with: .album, options: nil)
    guard (0..<albums.count).contains(where: { albums.object(at: $0).localIdentifier == album }) else {
        throw failure("Live Photo is missing from the requested album")
    }
    let options = PHAssetResourceRequestOptions()
    options.isNetworkAccessAllowed = false
    let originals = PHAssetResource.assetResources(for: asset).map { resource in
        LiveOriginal(owner: resource.assetLocalIdentifier, type: resource.type) { receive, complete in
            PHAssetResourceManager.default().requestData(for: resource, options: options,
                                                         dataReceivedHandler: receive, completionHandler: complete)
        }
    }
    try verifyLiveOriginals(originals, identifier: id, sources: expected.resources)
    return id
}

// LaunchServices gives the helper its own PhotoKit/TCC identity. The parent
// speaks the same JSONL protocol over a private local socket, not app stdio.
private func connectParent(socketPath: String, lockPath: String) throws -> Int32 {
    for path in [socketPath, lockPath] {
        let parent = URL(fileURLWithPath: path).deletingLastPathComponent().path
        let attrs = try FileManager.default.attributesOfItem(atPath: parent)
        guard path.hasPrefix("/"), attrs[.type] as? FileAttributeType == .typeDirectory,
              (attrs[.ownerAccountID] as? NSNumber)?.uint32Value == geteuid(),
              let permissions = attrs[.posixPermissions] as? NSNumber,
              permissions.intValue & 0o077 == 0 else { throw failure("IPC requires a private owned directory") }
    }
    let lock = Darwin.open(lockPath, O_CREAT | O_RDWR | O_NOFOLLOW, 0o600)
    guard lock >= 0 else { throw failure("Cannot open native writer lock") }
    var writer = flock()
    writer.l_type = Int16(F_WRLCK)
    writer.l_whence = Int16(SEEK_SET)
    guard Darwin.fcntl(lock, F_SETLK, &writer) == 0 else {
        Darwin.close(lock)
        throw failure("Another native PhotoKit writer is still active; reconcile before retry")
    }
    var address = sockaddr_un()
    address.sun_family = sa_family_t(AF_UNIX)
    let bytes = Array(socketPath.utf8) + [0]
    guard bytes.count <= MemoryLayout.size(ofValue: address.sun_path) else {
        Darwin.close(lock)
        throw failure("IPC socket path too long")
    }
    address.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)
    withUnsafeMutableBytes(of: &address.sun_path) { raw in raw.copyBytes(from: bytes) }
    let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
    guard fd >= 0 else { Darwin.close(lock); throw failure("Cannot create IPC socket") }
    let result = withUnsafePointer(to: &address) { pointer in
        pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
        }
    }
    guard result == 0, dup2(fd, STDIN_FILENO) >= 0, dup2(fd, STDOUT_FILENO) >= 0 else {
        Darwin.close(fd); Darwin.close(lock); throw failure("Cannot connect to import parent")
    }
    Darwin.close(fd)
    return lock // Kept until process exit, even if the parent dies during a commit.
}

private func emit(_ value: [String: Any]) throws {
    var data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys])
    data.append(10)
    try FileHandle.standardOutput.write(contentsOf: data)
}

private func durableJournal(_ value: [String: Any], at path: String, create: Bool) throws {
    let url = URL(fileURLWithPath: path)
    let parent = url.deletingLastPathComponent()
    let attributes = try FileManager.default.attributesOfItem(atPath: parent.path)
    guard path.hasPrefix("/"), attributes[.type] as? FileAttributeType == .typeDirectory,
          let permissions = attributes[.posixPermissions] as? NSNumber,
          permissions.intValue & 0o077 == 0 else {
        throw failure("Journal requires an absolute path in a private directory")
    }
    let data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys])
    if create {
        let fd = Darwin.open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0o600)
        guard fd >= 0 else { throw failure("Journal already exists or cannot be created: errno=\(errno)") }
        let file = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        try file.write(contentsOf: data)
        try file.synchronize()
        try file.close()
    } else {
        let attrs = try FileManager.default.attributesOfItem(atPath: path)
        guard attrs[.type] as? FileAttributeType == .typeRegular else {
            throw failure("Journal is not a regular file")
        }
        try data.write(to: url, options: .atomic)
        let file = try FileHandle(forWritingTo: url)
        try file.synchronize()
        try file.close()
    }
    let directory = Darwin.open(parent.path, O_RDONLY)
    guard directory >= 0 else { throw failure("Cannot open journal directory for sync") }
    defer { Darwin.close(directory) }
    guard Darwin.fsync(directory) == 0 else { throw failure("Cannot sync journal directory") }
}

private func authorize() throws {
    let done = DispatchSemaphore(value: 0)
    var status = PHAuthorizationStatus.notDetermined
    PHPhotoLibrary.requestAuthorization(for: .readWrite) { value in
        status = value
        done.signal()
    }
    guard done.wait(timeout: .now() + 120) == .success else {
        throw failure("PhotoKit authorization timed out; no import submitted")
    }
    guard status == .authorized else {
        throw failure("Full PhotoKit read/write authorization required (status \(status.rawValue)); no import submitted")
    }
}

private func visibleIdentifiers(_ identifiers: [String]) -> [String] {
    var result: [String] = []
    PHAsset.fetchAssets(withLocalIdentifiers: identifiers, options: nil).enumerateObjects { asset, _, _ in
        result.append(asset.localIdentifier)
    }
    return result.sorted()
}

private func verifyWitness(_ identifiers: [String]) throws {
    guard !identifiers.isEmpty, Set(identifiers).count == identifiers.count else {
        throw failure("Explicit target-library witness identifiers required")
    }
    let actual = visibleIdentifiers(identifiers)
    guard Set(actual) == Set(identifiers) else {
        throw failure("PhotoKit target does not contain the selected library witnesses; no import submitted")
    }
}

private func checkedAlbumTargets<Albums: Sequence>(
    _ candidates: Albums, expected: Set<String>,
    identifier: (Albums.Element) -> String, canAdd: (Albums.Element) -> Bool
) throws -> [String: Albums.Element] {
    var albums: [String: Albums.Element] = [:]
    for album in candidates {
        let id = identifier(album)
        guard expected.contains(id), albums[id] == nil, canAdd(album) else {
            throw failure("Requested PhotoKit destination is ambiguous or is not a writable album; no import submitted")
        }
        albums[id] = album
    }
    guard albums.count == expected.count else {
        throw failure("Requested album is not visible in the selected PhotoKit library; no import submitted")
    }
    return albums
}

private func importAlbums(_ assets: [ImportAsset]) throws -> [String: PHAssetCollection] {
    let identifiers = Set(assets.compactMap(\.albumIdentifier))
    guard identifiers.allSatisfy({ !$0.isEmpty && !$0.utf8.contains(0) }) else {
        throw failure("Invalid PhotoKit album identifier; no import submitted")
    }
    guard !identifiers.isEmpty else { return [:] }
    let fetched = PHAssetCollection.fetchAssetCollections(withLocalIdentifiers: identifiers.sorted(), options: nil)
    return try checkedAlbumTargets((0..<fetched.count).lazy.map(fetched.object(at:)), expected: identifiers,
                                   identifier: \.localIdentifier) { album in
        album.assetCollectionType == .album && album.assetCollectionSubtype == .albumRegular
            && album.canPerform(.addContent)
    }
}

private func testAlbumTargets() throws {
    struct Album {
        let id: String
        let writableUserAlbum: Bool
    }
    let first = Album(id: "first", writableUserAlbum: true)
    let second = Album(id: "second", writableUserAlbum: true)
    let readOnly = Album(id: first.id, writableUserAlbum: false)
    let expected: Set<String> = [first.id, second.id]
    let matches = try checkedAlbumTargets([second, first], expected: expected,
                                          identifier: \.id, canAdd: \.writableUserAlbum)
    guard Set(matches.keys) == expected else { throw failure("Exact album identifiers failed preflight") }
    for invalid in [[first, first], [first], [second, readOnly], [first, Album(id: "other", writableUserAlbum: true)]] {
        let result = try? checkedAlbumTargets(invalid, expected: expected, identifier: \.id, canAdd: \.writableUserAlbum)
        guard result == nil else { throw failure("An ambiguous or unavailable album passed preflight") }
    }
}

private func testGIFResource() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false,
                                            attributes: [.posixPermissions: 0o700])
    defer { try? FileManager.default.removeItem(at: directory) }
    let url = directory.appendingPathComponent("clip.gif")
    // Two synthetic 1x1 frames with distinct pixel values.
    let data = Data(base64Encoded: "R0lGODlhAQABAIAAAAAAAP///yH5BAAKAAAALAAAAAABAAEAAAICRAEAIfkEAAoAAAAsAAAAAAEAAQAAAgJMAQA7")!
    try data.write(to: url)
    let gif = ImportResource(path: url.path, kind: "photo", originalFilename: "clip.gif", blake3: "")
    let options = try gif.creationOptions()
    guard try gif.photoType == .photo, options.originalFilename == "clip.gif",
          options.uniformTypeIdentifier == UTType.gif.identifier,
          let image = CGImageSourceCreateWithURL(url as CFURL, nil), CGImageSourceGetCount(image) == 2,
          CGImageSourceCreateImageAtIndex(image, 1, nil) != nil else {
        throw failure("Synthetic animated GIF was not prepared as a GIF photo")
    }
    let wrongName = ImportResource(path: url.path, kind: "photo", originalFilename: "clip.mp4", blake3: "")
    guard (try? wrongName.creationOptions()) == nil else { throw failure("GIF accepted a video filename") }
    try Data("not a GIF".utf8).write(to: url)
    guard (try? gif.creationOptions()) == nil else { throw failure("GIF type assigned to invalid data") }
}

private func testMOVResource() throws {
    let movie = ImportResource(path: "/synthetic/clip.mov", kind: "video", originalFilename: "clip.mov", blake3: "")
    let options = try movie.creationOptions()
    guard try movie.photoType == .video, options.uniformTypeIdentifier == "com.apple.quicktime-movie" else {
        throw failure("MOV was not prepared as a QuickTime video")
    }
    let wrongKind = ImportResource(path: movie.path, kind: "photo", originalFilename: "clip.mov", blake3: "")
    let wrongName = ImportResource(path: movie.path, kind: "video", originalFilename: "clip.mp4", blake3: "")
    guard (try? wrongKind.creationOptions()) == nil, (try? wrongName.creationOptions()) == nil else {
        throw failure("MOV accepted a mismatched resource type or name")
    }
}

private func testLiveOriginals() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false,
                                            attributes: [.posixPermissions: 0o700])
    defer { try? FileManager.default.removeItem(at: directory) }
    func source(_ name: String, _ kind: String, _ bytes: String) throws -> ImportResource {
        let file = directory.appendingPathComponent(name)
        try Data(bytes.utf8).write(to: file)
        return ImportResource(path: file.path, kind: kind, originalFilename: name, blake3: String(repeating: "a", count: 64))
    }
    func stored(_ type: PHAssetResourceType, _ bytes: String, owner: String = "asset", error: Error? = nil) -> LiveOriginal {
        LiveOriginal(owner: owner, type: type) { receive, complete in
            receive(Data(bytes.utf8.prefix(2)))
            receive(Data(bytes.utf8.dropFirst(2)))
            complete(error)
            return 0
        }
    }
    let sources = try [source("test.heic", "photo", "still"), source("test.mov", "pairedVideo", "movie")]
    let photo = stored(.photo, "still")
    let video = stored(.pairedVideo, "movie")
    try verifyLiveOriginals([video, photo], identifier: "asset", sources: sources)
    for invalid in [[photo], [photo, photo], [photo, stored(.video, "movie")],
                    [photo, stored(.pairedVideo, "movie", owner: "other")],
                    [stored(.photo, "wrong"), video], [photo, stored(.pairedVideo, "movi")],
                    [photo, stored(.pairedVideo, "movie!")], [photo, stored(.pairedVideo, "")],
                    [photo, stored(.pairedVideo, "movie", error: failure("interrupted"))]] {
        guard (try? verifyLiveOriginals(invalid, identifier: "asset", sources: sources)) == nil else {
            throw failure("Invalid Live Photo originals passed verification")
        }
    }
    let pair = ImportAsset(entryID: "entry", resources: sources, albumIdentifier: "album")
    guard (try? pair.preparedOptions()) == nil else { throw failure("Unrelated bytes passed Live Photo preflight") }
}

private func importAssets(_ request: ImportRequest) throws -> [String: Any] {
    guard let assets = request.assets, !assets.isEmpty, assets.count <= 1000,
          Set(assets.map(\.entryID)).count == assets.count,
          assets.allSatisfy({ !$0.entryID.isEmpty }), let journal = request.journalPath else {
        throw failure("Import requires 1...1000 unique task entries and a durable journal")
    }
    // Validate all local inputs before creating any PhotoKit change request.
    let preparedOptions = try assets.map { try $0.preparedOptions() }
    try verifyWitness(request.witnessIdentifiers ?? [])
    let albums = try importAlbums(assets)
    let encoded = try JSONEncoder().encode(request)
    var record: [String: Any] = ["version": 1, "batchID": request.batchID, "state": "submitted",
        "request": try JSONSerialization.jsonObject(with: encoded)]
    try durableJournal(record, at: journal, create: true)
    let started = ProcessInfo.processInfo.systemUptime
    var identities: [[String: String]] = []
    var transactionError: Error?
    var committed = false
    let done = DispatchSemaphore(value: 0)
    PHPhotoLibrary.shared().performChanges({
        autoreleasepool {
            var albumChanges: [String: PHAssetCollectionChangeRequest] = [:]
            for (id, album) in albums {
                guard album.canPerform(.addContent),
                      let change = PHAssetCollectionChangeRequest(for: album) else { Darwin._exit(74) }
                albumChanges[id] = change
            }
            var albumAssets: [String: [PHObjectPlaceholder]] = [:]
            for (asset, resourceOptions) in zip(assets, preparedOptions) {
                let creation = PHAssetCreationRequest.forAsset()
                for (resource, options) in zip(asset.resources, resourceOptions) {
                    do {
                        creation.addResource(with: try resource.photoType, fileURL: URL(fileURLWithPath: resource.path), options: options)
                    } catch {
                        // Intent already durable. A worker exit is uncertain, never a rollback claim.
                        Darwin._exit(74)
                    }
                }
                guard let placeholder = creation.placeholderForCreatedAsset else { Darwin._exit(74) }
                identities.append(["entryID": asset.entryID, "localIdentifier": placeholder.localIdentifier])
                if let id = asset.albumIdentifier {
                    albumAssets[id, default: []].append(placeholder)
                }
            }
            for (id, placeholders) in albumAssets {
                guard let change = albumChanges[id] else { Darwin._exit(74) }
                change.addAssets(placeholders as NSArray)
            }
            record["identities"] = identities
            record["state"] = "identifier-known"
            do { try durableJournal(record, at: journal, create: false) }
            catch { Darwin._exit(74) }
        }
    }, completionHandler: { success, error in
        committed = success
        transactionError = error
        done.signal()
    })
    guard done.wait(timeout: .now() + 600) == .success else {
        // Do not accept another write while the prior transaction might still commit.
        try emit(["version": 1, "batchID": request.batchID, "state": "uncertain", "error": "PhotoKit transaction deadline exceeded; reconcile journal before retry"])
        Darwin._exit(75)
    }
    record["state"] = committed ? "committed" : "uncertain"
    record["transactionSeconds"] = ProcessInfo.processInfo.systemUptime - started
    var usage = rusage()
    if getrusage(RUSAGE_SELF, &usage) == 0 {
        record["peakRSSBytes"] = usage.ru_maxrss
        record["userCPUSeconds"] = Double(usage.ru_utime.tv_sec) + Double(usage.ru_utime.tv_usec) / 1_000_000
        record["systemCPUSeconds"] = Double(usage.ru_stime.tv_sec) + Double(usage.ru_stime.tv_usec) / 1_000_000
    }
    if let error = transactionError { record["error"] = error.localizedDescription }
    try durableJournal(record, at: journal, create: false)
    // Success is not custody proof. Rust must re-query original resources and hash them.
    return record
}

// Runs independently of the PhotoKit writer. A packet copy can still change
// AAC priming, edit lists or playback length in Apple's demuxer.
private struct AACPlayback: Equatable {
    private struct Track: Equatable {
        let range: CMTimeRange
        let sourceDuration: CMTime
        let audioStart: CMTime?
        let target: CMTimeRange

        init(_ track: AVAssetTrack) async throws {
            let (local, time, segments) = try await track.load(.isSelfContained, .timeRange, .segments)
            guard local, segments.count == 1, !segments[0].isEmpty else { throw failure("Unsupported media track") }
            let mapping = segments[0].timeMapping
            range = time
            // Video reordering may move the decode origin without moving any
            // displayed frame. Rust checks each displayed PTS independently.
            sourceDuration = mapping.source.duration
            audioStart = track.mediaType == .audio ? mapping.source.start : nil
            target = mapping.target
            guard [range, mapping.source, target].allSatisfy({
                $0.start.isNumeric && $0.duration.isNumeric && $0.duration > .zero
            }) else { throw failure("Invalid media timing") }
        }
    }

    private let duration: CMTime
    private let audio: Track
    private let video: Track
    private let format: CMFormatDescription
    private let samples: Int64
    private let pcm: SHA256.Digest

    init(_ path: String) async throws {
        guard path.hasPrefix("/"), !path.utf8.contains(0),
              try FileManager.default.attributesOfItem(atPath: path)[.type] as? FileAttributeType == .typeRegular
        else { throw failure("Invalid media file") }
        let url = URL(fileURLWithPath: path)
        guard try url.resourceValues(forKeys: [.volumeIsLocalKey]).volumeIsLocal == true else {
            throw failure("Local file required")
        }
        let asset = AVURLAsset(url: url, options: [
            AVURLAssetPreferPreciseDurationAndTimingKey: true,
            AVURLAssetReferenceRestrictionsKey: AVAssetReferenceRestrictions.forbidAll.rawValue
        ])
        let (length, tracks) = try await asset.load(.duration, .tracks)
        guard length.isNumeric, length > .zero, tracks.count == 2,
              let sound = tracks.first(where: { $0.mediaType == .audio }),
              let picture = tracks.first(where: { $0.mediaType == .video }) else { throw failure("Unexpected tracks") }
        let descriptions = try await sound.load(.formatDescriptions)
        guard descriptions.count == 1, let codec = descriptions[0].audioStreamBasicDescription?.mFormatID,
              [kAudioFormatMPEG4AAC, kAudioFormatMPEG4AAC_HE, kAudioFormatMPEG4AAC_HE_V2].contains(codec)
        else { throw failure("Expected a single AAC format") }
        duration = length
        audio = try await Track(sound)
        video = try await Track(picture)
        // Inspect the trimmed presentation clock independently of PCM buffer boundaries.
        let reader = try AVAssetReader(asset: asset)
        reader.timeRange = audio.range
        let output = AVAssetReaderTrackOutput(track: sound, outputSettings: nil)
        guard reader.canAdd(output) else { throw failure("Unsupported audio") }
        var next = audio.range.start
        func inspect(_ buffer: CMSampleBuffer) throws {
            // Empty end markers carry no samples. Priming packets can be fully trimmed.
            if buffer.numSamples == 0 && buffer.duration == .zero { return }
            let span = buffer.outputDuration
            guard buffer.numSamples > 0, span.isNumeric, span >= .zero,
                  buffer.outputPresentationTimeStamp == next else {
                throw failure("Discontinuous AAC playback")
            }
            next = next + span
        }
        @available(macOS, deprecated: 27.0)
        func readLegacyBuffers() throws {
            reader.add(output)
            guard reader.startReading() else { throw failure("Cannot read AAC samples") }
            while let buffer = output.copyNextSampleBuffer() { try inspect(buffer) }
        }
        #if compiler(>=6.2)
        if #available(macOS 26.0, *) {
            let buffers = reader.outputProvider(for: output)
            try reader.start()
            while let sample = try await buffers.next() {
                try sample.withUnsafeSampleBuffer { buffer in try inspect(buffer) }
            }
        } else {
            try readLegacyBuffers()
        }
        #else
        try readLegacyBuffers()
        #endif
        guard reader.status == .completed, next == audio.range.end else {
            throw failure("Incomplete AAC playback")
        }

        // HE-AAC decoded by AVAssetReader can vary between reads of identical bytes.
        // Decode sequentially at the native output rate, including SBR and parametric stereo.
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: true)
        let decoded = file.processingFormat
        let frames = file.length
        guard frames > 0, let rate = Int32(exactly: decoded.sampleRate), rate > 0,
              CMTime(value: frames, timescale: rate) == audio.range.duration,
              decoded.channelCount > 0, decoded.isInterleaved,
              let block = AVAudioPCMBuffer(pcmFormat: decoded, frameCapacity: 8192)
        else { throw failure("Invalid decoded audio range") }
        var hash = SHA256(), count: Int64 = 0
        while count < frames {
            let requested = AVAudioFrameCount(min(frames - count, Int64(block.frameCapacity)))
            try file.read(into: block, frameCount: requested)
            let list = block.audioBufferList.pointee
            let bytes = list.mBuffers
            guard block.frameLength > 0, block.frameLength <= requested, list.mNumberBuffers == 1,
                  bytes.mNumberChannels == decoded.channelCount, let data = bytes.mData,
                  Int(bytes.mDataByteSize) == Int(block.frameLength) * Int(decoded.channelCount) * MemoryLayout<Float>.size
            else { throw failure("Incomplete PCM") }
            hash.update(bufferPointer: UnsafeRawBufferPointer(start: data, count: Int(bytes.mDataByteSize)))
            count += Int64(block.frameLength)
        }
        format = decoded.formatDescription
        samples = count
        pcm = hash.finalize()
    }

    static func verify() async throws -> Bool {
        var line = Data()
        while line.count < 16_384 {
            let byte = fgetc(stdin)
            if byte == 10 {
                guard !line.contains(0) else { break }
                let paths = try JSONDecoder().decode([String].self, from: line)
                guard paths.count == 2 else { break }
                return try await AACPlayback(paths[0]) == AACPlayback(paths[1])
            }
            guard byte != EOF else { break }
            line.append(UInt8(byte))
        }
        throw failure("Invalid audio playback proof")
    }
}

@main
private struct PhotosImportHelper {
    static func main() {
        let args = CommandLine.arguments
        if Array(args.dropFirst()) == ["--verify-aac-playback"] {
            Task.detached {
                do {
                    guard try await AACPlayback.verify() else { Darwin.exit(2) }
                    print("aac-playback-ok")
                    Darwin.exit(0)
                } catch {
                    fputs("AAC playback could not be verified\n", stderr)
                    Darwin.exit(1)
                }
            }
            dispatchMain()
        }
        if Array(args.dropFirst()) == ["--self-test"] {
            do {
                try testAlbumTargets()
                try testGIFResource()
                try testMOVResource()
                try testLiveOriginals()
            }
            catch { fputs("\(error.localizedDescription)\n", stderr); Darwin.exit(1) }
            return
        }
        var writerLock: Int32 = -1
        if args.count == 5, args[1] == "--socket", args[3] == "--lock" {
            do { writerLock = try connectParent(socketPath: args[2], lockPath: args[4]) }
            catch { fputs("\(error.localizedDescription)\n", stderr); Darwin.exit(74) }
        } else if args.count != 1 {
            fputs("Usage: mfb-photos-import [--socket path --lock path | --self-test]\n", stderr)
            Darwin.exit(64)
        }
        defer { if writerLock >= 0 { Darwin.close(writerLock) } }
        DispatchQueue.global(qos: .userInitiated).async {
            while let line = readLine() {
                autoreleasepool {
                    var batch = ""
                    do {
                        guard line.utf8.count <= 4 * 1024 * 1024 else { throw failure("Oversized request") }
                        let request = try JSONDecoder().decode(ImportRequest.self, from: Data(line.utf8))
                        batch = request.batchID
                        guard request.version == 1 else { throw failure("Unsupported PhotoKit protocol version") }
                        switch request.operation {
                        case "probe":
                            try authorize()
                            try verifyWitness(request.witnessIdentifiers ?? [])
                            try emit(["version": 1, "batchID": batch, "state": "ready", "writerConcurrency": 1])
                        case "import":
                            guard PHPhotoLibrary.authorizationStatus(for: .readWrite) == .authorized else {
                                throw failure("Probe/authorization must succeed before import")
                            }
                            let result = try importAssets(request)
                            try emit(result)
                            if result["state"] as? String != "committed" { Darwin._exit(75) }
                        case "reconcile":
                            try verifyWitness(request.witnessIdentifiers ?? [])
                            try emit(["version": 1, "batchID": batch, "state": "reconciled", "visibleIdentifiers": visibleIdentifiers(request.identifiers ?? [])])
                        case "preflightLivePhoto":
                            guard let assets = request.assets, assets.count == 1,
                                  assets[0].resources.contains(where: { $0.kind == "pairedVideo" }) else {
                                throw failure("Expected one Live Photo for preflight")
                            }
                            _ = try assets[0].preparedOptions()
                            try verifyWitness(request.witnessIdentifiers ?? [])
                            _ = try importAlbums(assets)
                            try emit(["version": 1, "batchID": batch, "state": "readyLivePhoto"])
                        case "verifyLivePhoto":
                            guard PHPhotoLibrary.authorizationStatus(for: .readWrite) == .authorized else {
                                throw failure("Full PhotoKit authorization required for Live Photo verification")
                            }
                            let id = try verifyLivePhoto(request)
                            try emit(["version": 1, "batchID": batch, "state": "verifiedLivePhoto", "identifiers": [id]])
                        default: throw failure("Unknown PhotoKit operation")
                        }
                    } catch {
                        do { try emit(["version": 1, "batchID": batch, "state": "error", "error": error.localizedDescription]) }
                        catch { Darwin._exit(74) }
                        // Stop this session. A journal may already contain an intent
                        // or committed identifiers; later requests must not run blindly.
                        Darwin._exit(75)
                    }
                }
            }
            Darwin.exit(0)
        }
        RunLoop.main.run()
    }
}
