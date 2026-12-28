import Cocoa
import WebKit
final class Editor: WKWebView {
    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation { .copy }
    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation { .copy }
    override func performDragOperation(_ sender:NSDraggingInfo) -> Bool {
        guard let files=sender.draggingPasteboard.readObjects(forClasses:[NSURL.self],options:[.urlReadingFileURLsOnly:true]) as? [URL] else{return false}
        callAsyncJavaScript("window.northDrop(paths)", arguments:["paths":files.map{$0.path}],in:nil,in:.page,completionHandler:nil)
        return true
    }
}
final class Studio: NSObject, NSApplicationDelegate, WKScriptMessageHandler, WKNavigationDelegate, NSWindowDelegate {
    var window:NSWindow!
    var web:Editor!
    let process=Process()
    var origin=""
    var working=false
    var stopping=false
    let root=Bundle.main.resourceURL!.appendingPathComponent("Studio")
    let smoke=ProcessInfo.processInfo.environment["NORTH_SMOKE"]=="1"
    func applicationDidFinishLaunching(_ notification:Notification){
        let bar=NSMenu()
        let menu=NSMenu()
        let main=NSMenuItem();bar.addItem(main);main.submenu=menu
        menu.addItem(withTitle:"退出 North Color Studio AI",action:#selector(NSApplication.terminate(_:)),keyEquivalent:"q")
        let edit=NSMenuItem();bar.addItem(edit);edit.submenu=NSMenu(title:"编辑")
        for (label,act,key) in [("剪切","cut:","x"),("拷贝","copy:","c"),("粘贴","paste:","v"),("全选","selectAll:","a")] {
            edit.submenu?.addItem(withTitle:label,action:NSSelectorFromString(act),keyEquivalent:key)
        }
        NSApp.mainMenu=bar
        let screen=NSScreen.main?.visibleFrame ?? NSRect(x:0,y:0,width:1500,height:960)
        let size=NSRect(x:0,y:0,width:min(1620,screen.width-50),height:min(1000,screen.height-66))
        window=NSWindow(contentRect:size,styleMask:[.titled,.closable,.resizable,.miniaturizable],backing:.buffered,defer:false)
        window.title="North Color Studio AI"
        window.appearance=NSAppearance(named:.darkAqua)
        window.minSize=NSSize(width:1000,height:690)
        window.isReleasedWhenClosed=false
        window.delegate=self
        let config=WKWebViewConfiguration()
        config.userContentController.add(self,name:"studio")
        web=Editor(frame:size,configuration:config)
        web.navigationDelegate=self
        web.registerForDraggedTypes([.fileURL])
        window.contentView=web
        window.center();window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps:true)
        web.loadHTMLString("<body style='background:#14171a;color:#b9c7cd;font:16px system-ui;display:grid;place-items:center'>North Color Studio AI　·　正在启动本地引擎…</body>",baseURL:nil)
        if smoke {
            DispatchQueue.main.asyncAfter(deadline:.now()+8) {
                self.web.takeSnapshot(with:nil){ img,err in
                    guard let data=img?.tiffRepresentation,let rep=NSBitmapImageRep(data:data),let png=rep.representation(using:.png,properties:[:]) else{return}
                    try? png.write(to: FileManager.default.temporaryDirectory.appendingPathComponent("north-desktop.png"))
                }
            }
        }
        let pipe=Pipe()
        process.executableURL=root.appendingPathComponent("runtime/bin/python3.12")
        process.currentDirectoryURL=root
        process.arguments=["-B","-E","-s","-u",root.appendingPathComponent("studio.py").path]
        process.standardOutput=pipe
        let log=FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/NorthColorStudio.log")
        FileManager.default.createFile(atPath:log.path,contents:nil)
        process.standardError=try? FileHandle(forWritingTo:log)
        process.terminationHandler={_ in DispatchQueue.main.async{if !self.stopping {self.working=false;self.fail("请查看 ~/Library/Logs/NorthColorStudio.log")}}}
        do {try process.run()} catch {fail(error.localizedDescription);return}
        DispatchQueue.global().async {
            let data=pipe.fileHandleForReading.availableData
            let line=String(decoding:data,as:UTF8.self).split(separator:"\n").first.map(String.init) ?? ""
            DispatchQueue.main.async {
                if line.hasPrefix("http://127.0.0.1:"),let url=URL(string:line){self.origin=line;self.web.load(URLRequest(url:url))}
            }
        }
    }
    func fail(_ message:String){
        let a=NSAlert();a.messageText="本地引擎启动失败";a.informativeText=message;a.runModal();NSApp.terminate(nil)
    }
    func webView(_ webView:WKWebView,decidePolicyFor action:WKNavigationAction,decisionHandler:@escaping(WKNavigationActionPolicy)->Void){
        let url=action.request.url?.absoluteString ?? ""
        decisionHandler((url=="about:blank" || (!origin.isEmpty && url.hasPrefix(origin))) ? .allow : .cancel)
    }
    func userContentController(_ c:WKUserContentController,didReceive msg:WKScriptMessage){
        guard !origin.isEmpty,msg.frameInfo.isMainFrame,web.url?.absoluteString.hasPrefix(origin)==true,
            let d=msg.body as? [String:Any],let action=d["action"] as? String else{return}
        if action=="busy"{working=d["busy"] as? Bool ?? false;return}
        if action=="show",let path=d["path"] as? String {
            var dir:ObjCBool=false
            if FileManager.default.fileExists(atPath:path,isDirectory:&dir),dir.boolValue{NSWorkspace.shared.open(URL(fileURLWithPath:path))}
            return
        }
        guard ["add","out"].contains(action) else{return}
        let p=NSOpenPanel();p.canChooseDirectories=true;p.canCreateDirectories=true
        p.canChooseFiles=action=="add";p.allowsMultipleSelection=action=="add"
        p.prompt=action=="add" ? "导入照片或文件夹" : "选择导出位置"
        p.beginSheetModal(for:window){ response in
            if response == .OK {
                self.web.callAsyncJavaScript("window.northPick(action, paths)",arguments:["action":action,"paths":p.urls.map{$0.path}],in:nil,in:.page,completionHandler:nil)
            }
        }
    }
    func windowShouldClose(_ sender:NSWindow)->Bool { NSApp.terminate(nil);return false }
    func applicationShouldTerminate(_ sender:NSApplication)->NSApplication.TerminateReply {
        if working && process.isRunning {
            let a=NSAlert();a.messageText="仍有照片等待导出";a.informativeText="请完成当前任务或取消排队中的照片，再退出应用。";a.runModal()
            return .terminateCancel
        }
        stopping=true
        if process.isRunning{process.terminate()}
        return .terminateNow
    }
}
let app=NSApplication.shared
let studio=Studio()
app.setActivationPolicy(.regular)
app.delegate=studio
app.run()
