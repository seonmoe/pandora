//! Native launcher dialogs. The callback pumps a nonblocking progress source
//! on the UI thread, so waiting for a worker never freezes the Cancel button.

use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};

use anyhow::{Result, bail};
use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::System::Com::{
    COINIT_APARTMENTTHREADED, CoInitializeEx, CoTaskMemFree, CoUninitialize,
};
use windows_sys::Win32::UI::Controls::*;
use windows_sys::Win32::UI::Shell::{
    BIF_EDITBOX, BIF_NEWDIALOGSTYLE, BIF_NONEWFOLDERBUTTON, BIF_RETURNONLYFSDIRS, BROWSEINFOW,
    SHBrowseForFolderW, SHGetPathFromIDListEx, ShellExecuteW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    IDCANCEL, MB_ICONERROR, MB_OK, MessageBoxW, SW_SHOWNORMAL, SendMessageW,
};

const TITLE: &str = "Pandora";
const FIRST_OPTION: i32 = 200;

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

pub fn error(message: &str) {
    // SAFETY: both UTF-16 strings live through the modal call.
    unsafe {
        MessageBoxW(
            null_mut(),
            wide(message).as_ptr(),
            wide(TITLE).as_ptr(),
            MB_OK | MB_ICONERROR,
        )
    };
}

pub fn open_log(path: &Path) -> Result<()> {
    let file: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: the terminated path and verb live through the synchronous shell call.
    let result = unsafe { ShellExecuteW(null_mut(), wide("open").as_ptr(), file.as_ptr(), null(), null(), SW_SHOWNORMAL) };
    if result as isize <= 32 {
        bail!("Windows could not open the preparation log at {}", path.display());
    }
    Ok(())
}

pub fn choose(heading: &str, body: &str, options: &[&str]) -> Result<Option<usize>> {
    choose_with_icon(heading, body, options, null())
}

pub fn confirm_warning(heading: &str, body: &str) -> Result<bool> {
    Ok(choose_with_icon(heading, body, &["Continue", "Quit"], TD_WARNING_ICON)? == Some(0))
}

fn choose_with_icon(heading: &str, body: &str, options: &[&str], icon: windows_sys::core::PCWSTR) -> Result<Option<usize>> {
    let buttons: Vec<_> = options.iter().map(|text| wide(text)).collect();
    let links: Vec<_> = buttons
        .iter()
        .enumerate()
        .map(|(i, text)| TASKDIALOG_BUTTON {
            nButtonID: FIRST_OPTION + i as i32,
            pszButtonText: text.as_ptr(),
        })
        .collect();
    let mut button = 0;
    task(
        heading,
        body,
        &mut button,
        TASKDIALOGCONFIG {
            dwFlags: TDF_USE_COMMAND_LINKS | TDF_ALLOW_DIALOG_CANCELLATION,
            Anonymous1: TASKDIALOGCONFIG_0 { pszMainIcon: icon },
            cButtons: links.len() as u32,
            pButtons: links.as_ptr(),
            nDefaultButton: FIRST_OPTION,
            ..Default::default()
        },
    )?;
    Ok((button - FIRST_OPTION).try_into().ok())
}

pub struct Meter {
    pub text: String,
    pub percent: Option<u8>,
}

pub enum Update {
    Waiting,
    Progress(Meter),
    Done,
}

struct ProgressCallback<'a> {
    poll: &'a mut dyn FnMut() -> Update,
    determinate: bool,
    complete: bool,
    text: String,
}

pub fn progress(heading: &str, body: &str, mut poll: impl FnMut() -> Update) -> Result<bool> {
    let mut callback = ProgressCallback {
        poll: &mut poll,
        determinate: false,
        complete: false,
        text: body.into(),
    };
    let mut button = 0;
    task(
        heading,
        body,
        &mut button,
        TASKDIALOGCONFIG {
            dwFlags: TDF_SHOW_MARQUEE_PROGRESS_BAR
                | TDF_CALLBACK_TIMER
                | TDF_ALLOW_DIALOG_CANCELLATION
                | TDF_CAN_BE_MINIMIZED,
            dwCommonButtons: TDCBF_CANCEL_BUTTON,
            nDefaultButton: IDCANCEL,
            pfCallback: Some(tick),
            lpCallbackData: (&raw mut callback) as isize,
            ..Default::default()
        },
    )?;
    Ok(callback.complete)
}

unsafe extern "system" fn tick(hwnd: HWND, event: u32, _: usize, _: isize, data: isize) -> i32 {
    match event as i32 {
        TDN_CREATED => {
            // SAFETY: this is a message to the live dialog.
            unsafe { SendMessageW(hwnd, TDM_SET_PROGRESS_BAR_MARQUEE as u32, 1, 0) };
        }
        TDN_TIMER => {
            // SAFETY: TaskDialogIndirect calls back synchronously before progress returns.
            let callback = unsafe { &mut *(data as *mut ProgressCallback<'_>) };
            match (callback.poll)() {
                Update::Waiting => {}
                Update::Progress(meter) => {
                    let determinate = meter.percent.is_some();
                    // SAFETY: these are synchronous messages to the live dialog, which copies text.
                    unsafe {
                        if determinate != callback.determinate {
                            callback.determinate = determinate;
                            if determinate {
                                SendMessageW(hwnd, TDM_SET_PROGRESS_BAR_MARQUEE as u32, 0, 0);
                                SendMessageW(hwnd, TDM_SET_MARQUEE_PROGRESS_BAR as u32, 0, 0);
                            } else {
                                SendMessageW(hwnd, TDM_SET_MARQUEE_PROGRESS_BAR as u32, 1, 0);
                                SendMessageW(hwnd, TDM_SET_PROGRESS_BAR_MARQUEE as u32, 1, 0);
                            }
                        }
                        if let Some(percent) = meter.percent {
                            SendMessageW(hwnd, TDM_SET_PROGRESS_BAR_POS as u32, percent.into(), 0);
                        }
                        if meter.text != callback.text {
                            let text = wide(&meter.text);
                            SendMessageW(hwnd, TDM_SET_ELEMENT_TEXT as u32, TDE_CONTENT as usize, text.as_ptr() as isize);
                            callback.text = meter.text;
                        }
                    }
                }
                Update::Done => {
                    callback.complete = true;
                    // SAFETY: this closes the live dialog using its only button.
                    unsafe { SendMessageW(hwnd, TDM_CLICK_BUTTON as u32, IDCANCEL as usize, 0) };
                }
            }
        }
        _ => {}
    }
    0
}

fn task(heading: &str, body: &str, button: &mut i32, mut config: TASKDIALOGCONFIG) -> Result<()> {
    let title = wide(TITLE);
    let heading = wide(heading);
    let body = wide(body);
    config.cbSize = size_of::<TASKDIALOGCONFIG>() as u32;
    config.pszWindowTitle = title.as_ptr();
    config.pszMainInstruction = heading.as_ptr();
    config.pszContent = body.as_ptr();
    config.cxWidth = 265;
    // SAFETY: the config and all strings, buttons and callback data outlive the modal call.
    let hr = unsafe { TaskDialogIndirect(&config, button, null_mut(), null_mut()) };
    if hr < 0 {
        bail!("Windows could not open the launcher dialog (0x{hr:08x})");
    }
    Ok(())
}

pub fn folder() -> Result<Option<PathBuf>> {
    let title = wide("Choose the folder containing your game files.");
    let mut display_name = [0; 260];
    let config = BROWSEINFOW {
        pszDisplayName: display_name.as_mut_ptr(),
        lpszTitle: title.as_ptr(),
        ulFlags: BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE | BIF_EDITBOX | BIF_NONEWFOLDERBUTTON,
        ..Default::default()
    };
    // SAFETY: this thread owns the COM apartment and all dialog buffers.
    unsafe {
        let hr = CoInitializeEx(null(), COINIT_APARTMENTTHREADED as u32);
        if hr < 0 {
            bail!("Windows could not open the folder picker (0x{hr:08x})");
        }
        let item = SHBrowseForFolderW(&config);
        let mut path = vec![0; 32768];
        let selected = !item.is_null()
            && SHGetPathFromIDListEx(item, path.as_mut_ptr(), path.len() as u32, 0) != 0;
        CoTaskMemFree(item.cast());
        CoUninitialize();
        if item.is_null() {
            return Ok(None);
        }
        if !selected {
            bail!("Choose a folder on a local disk or network drive.");
        }
        let end = path.iter().position(|&c| c == 0).unwrap_or(path.len());
        Ok(Some(std::ffi::OsString::from_wide(&path[..end]).into()))
    }
}

/// A GUI-subsystem executable starts without a console on double-click.
/// CLI tools retain redirected standard handles or attach to their caller.
pub fn attach_console() {
    use windows_sys::Win32::System::Console::{
        ATTACH_PARENT_PROCESS, AttachConsole, GetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE,
    };
    // SAFETY: these are queries on our process and attachment to its parent.
    unsafe {
        if GetStdHandle(STD_OUTPUT_HANDLE).is_null() && GetStdHandle(STD_ERROR_HANDLE).is_null() {
            AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}
