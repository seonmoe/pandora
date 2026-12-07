//! Graphics bundles shared by the Windows launcher and the in-game menu.

pub const KEY: &str = "VICTORY_MENU_PRESET";
pub const PERFORMANCE: &str = "performance";
pub const BALANCED: &str = "balanced";
pub const QUALITY: &str = "quality";

/// The console profile and picture size already understood by the launcher.
pub fn settings(preset: &str) -> Option<(&'static str, &'static str)> {
    match preset {
        PERFORMANCE => Some(("series-s", "1440")),
        BALANCED => Some(("series-x", "1440")),
        QUALITY => Some(("series-x", "4k")),
        _ => None,
    }
}

/// Series S has the smaller scene and memory footprint. Series X at 1440p
/// is the starting point on higher-memory cards. 4K is an explicit choice.
pub fn recommended(dedicated_bytes: Option<u64>) -> &'static str {
    if dedicated_bytes.is_some_and(|bytes| bytes >= 10 << 30) {
        BALANCED
    } else {
        PERFORMANCE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recommendation_uses_the_selected_gpus_dedicated_memory() {
        assert_eq!(recommended(None), PERFORMANCE);
        assert_eq!(recommended(Some(8 << 30)), PERFORMANCE);
        assert_eq!(recommended(Some((10 << 30) - 1)), PERFORMANCE);
        assert_eq!(recommended(Some(10 << 30)), BALANCED);
        assert_eq!(recommended(Some(32 << 30)), BALANCED);
        assert_eq!(settings(QUALITY), Some(("series-x", "4k")));
    }
}
