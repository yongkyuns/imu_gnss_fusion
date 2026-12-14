//! Write an already-built report to a native file or browser download.

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn save_export(
    file_name: &str,
    contents: &str,
    _mime: &str,
    directory: &str,
) -> anyhow::Result<String> {
    use anyhow::Context as _;
    use std::io::Write as _;

    let path = std::path::Path::new(directory).join(file_name);
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .with_context(|| format!("Could not create {}", path.display()))?;
    file.write_all(contents.as_bytes())
        .with_context(|| format!("Could not write {}", path.display()))?;
    let path = path.canonicalize().unwrap_or(path);
    Ok(format!("Saved {}", path.display()))
}

#[cfg(target_arch = "wasm32")]
pub(super) fn save_export(
    file_name: &str,
    contents: &str,
    mime: &str,
    _directory: &str,
) -> anyhow::Result<String> {
    use anyhow::Context as _;
    use wasm_bindgen::{JsCast as _, JsValue, closure::Closure};
    use web_sys::{Blob, BlobPropertyBag, HtmlAnchorElement, Url};

    let browser_error = |error: JsValue| anyhow::anyhow!("Browser download failed: {error:?}");
    let window = web_sys::window().context("Browser window is unavailable")?;
    let document = window
        .document()
        .context("Browser document is unavailable")?;
    let body = document.body().context("Browser document has no body")?;
    let anchor = document
        .create_element("a")
        .map_err(browser_error)?
        .dyn_into::<HtmlAnchorElement>()
        .map_err(|_| anyhow::anyhow!("Could not create a browser download link"))?;
    anchor.set_download(file_name);
    anchor.set_hidden(true);

    let parts = js_sys::Array::new();
    parts.push(&JsValue::from_str(contents));
    let options = BlobPropertyBag::new();
    options.set_type(mime);
    let blob =
        Blob::new_with_str_sequence_and_options(parts.as_ref(), &options).map_err(browser_error)?;
    let url = Url::create_object_url_with_blob(&blob).map_err(browser_error)?;
    anchor.set_href(&url);
    if let Err(error) = body.append_child(&anchor) {
        let _ = Url::revoke_object_url(&url);
        return Err(browser_error(error));
    }

    // Keep the URL alive while the browser starts reading the download. The
    // one-shot callback releases its capture when called, without a leaked Closure.
    let cleanup = Closure::once_into_js(move || {
        let _ = Url::revoke_object_url(&url);
    });
    let cleanup_function = cleanup.unchecked_ref::<js_sys::Function>();
    if let Err(error) =
        window.set_timeout_with_callback_and_timeout_and_arguments_0(cleanup_function, 30_000)
    {
        anchor.remove();
        let _ = cleanup_function.call0(&JsValue::UNDEFINED);
        return Err(browser_error(error));
    }
    anchor.click();
    anchor.remove();
    Ok("Download started".to_owned())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::save_export;

    #[test]
    fn native_export_preserves_an_existing_file() -> anyhow::Result<()> {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let directory =
            std::env::temp_dir().join(format!("imu-gnss-export-{}-{unique}", std::process::id()));
        std::fs::create_dir(&directory)?;
        let folder = directory.to_string_lossy();
        let message = save_export("result.json", "first result", "application/json", &folder)?;
        assert!(message.starts_with("Saved "));
        assert!(save_export("result.json", "replacement", "application/json", &folder).is_err());
        assert_eq!(
            std::fs::read_to_string(directory.join("result.json"))?,
            "first result"
        );
        std::fs::remove_dir_all(directory)?;
        Ok(())
    }
}
