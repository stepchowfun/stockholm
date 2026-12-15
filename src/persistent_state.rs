use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use std::{
    env,
    fs::{create_dir_all, read_to_string},
    io::{self, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

#[cfg(unix)]
use std::fs::File;

// This open order is managed by Stockholm. `Clone` is derived due to [ref:shared_state_is_clone].
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OpenOrder {
    // The stable Stockholm-generated reference attached to the order
    pub order_ref: String,

    // The permanent order identifier, once assigned by Interactive Brokers
    pub perm_id: Option<i64>,

    // The moment the order was created or first observed, persisted as a Unix timestamp
    #[serde(with = "jiff::fmt::serde::timestamp::second::required")]
    pub created_at: Timestamp,

    // The most recent cancellation attempt, persisted as a Unix timestamp when present
    #[serde(default, with = "jiff::fmt::serde::timestamp::second::optional")]
    pub last_cancelled_at: Option<Timestamp>,
}

// This program state is persisted by the run subcommand. `Clone` is derived due to
// [ref:shared_state_is_clone].
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PersistentState {
    // The open orders currently managed by Stockholm
    pub open_orders: Vec<OpenOrder>,
}

// Locate the platform-specific file where the program state is persisted.
fn path() -> Option<PathBuf> {
    // [tag:state_path_has_parent]
    dirs::data_local_dir()
        .or_else(|| {
            // Fall back to `LOCALAPPDATA` when the platform data directory is unavailable.
            env::var("LOCALAPPDATA").ok().map(Into::into)
        })
        .map(|path| path.join("stockholm/state.yml"))
}

// Return the state in which the program starts if no state was loaded from disk.
pub fn initial() -> PersistentState {
    PersistentState {
        open_orders: Vec::new(),
    }
}

// Load the program state from disk.
pub fn load() -> io::Result<PersistentState> {
    // Read and deserialize the state when a platform data directory is available.
    if let Some(path) = path() {
        let yaml = read_to_string(path)?;
        yaml_serde::from_str(&yaml).map_err(io::Error::other)
    } else {
        Err(io::Error::other("Unable to locate data directory."))
    }
}

// Save the program state to disk atomically.
pub fn save(persistent_state: &PersistentState) -> io::Result<()> {
    // Serialize and persist the state when a platform data directory is available.
    if let Some(path) = path() {
        // The `unwrap` is safe because serialization should never fail.
        let payload = yaml_serde::to_string(persistent_state).unwrap();

        // List the state file's directory followed by its ancestors, where an empty path refers to
        // the working directory. The `unwrap` is safe due to [ref:state_path_has_parent].
        let directories: Vec<&Path> = path
            .parent()
            .unwrap()
            .ancestors()
            .map(|directory| {
                if directory.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    directory
                }
            })
            .collect();

        // Count the directories that don't exist yet. Creating each one adds an entry to the
        // directory above it.
        #[cfg(unix)]
        let missing = directories
            .iter()
            .take_while(|directory| !directory.exists())
            .count();

        // Create the missing directories, then durably write a temporary file and rename it over
        // the state file.
        create_dir_all(directories[0])?;
        let mut temp_file = NamedTempFile::new_in(directories[0])?;
        temp_file.write_all(payload.as_bytes())?;
        temp_file.as_file().sync_all()?;
        temp_file.persist(&path)?;

        // Sync the state file's directory, which the rename changed, and each directory that
        // gained an entry, so they survive a power loss. Windows can't open a directory with
        // `File::open`, so this only happens on Unix.
        #[cfg(unix)]
        for directory in directories.iter().take(missing + 1) {
            File::open(directory)?.sync_all()?;
        }
    } else {
        return Err(io::Error::other("Unable to locate data directory."));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{OpenOrder, PersistentState};
    use jiff::Timestamp;

    #[test]
    fn load_orders_without_cancellation_timestamps() {
        // Preserve compatibility with state files written before cancellation retries existed.
        let persistent_state: PersistentState = yaml_serde::from_str(
            "open_orders:\n- order_ref: stockholm:test\n  perm_id: null\n  created_at: 0\n",
        )
        .unwrap();

        assert_eq!(persistent_state.open_orders.len(), 1);
        assert_eq!(persistent_state.open_orders[0].last_cancelled_at, None);
    }

    #[test]
    fn persist_timestamps_as_unix_seconds() {
        // Write both timestamps as whole seconds since the Unix epoch, as earlier versions did.
        let persistent_state = PersistentState {
            open_orders: vec![OpenOrder {
                order_ref: "stockholm:test".to_string(),
                perm_id: Some(42_i64),
                created_at: Timestamp::from_second(1_800_000_000_i64).unwrap(),
                last_cancelled_at: Some(Timestamp::from_second(1_800_000_060_i64).unwrap()),
            }],
        };
        let yaml = yaml_serde::to_string(&persistent_state).unwrap();
        assert!(yaml.contains("created_at: 1800000000\n"));
        assert!(yaml.contains("last_cancelled_at: 1800000060\n"));

        // Read the same timestamps back.
        let loaded: PersistentState = yaml_serde::from_str(&yaml).unwrap();
        assert_eq!(
            loaded.open_orders[0].created_at,
            persistent_state.open_orders[0].created_at,
        );
        assert_eq!(
            loaded.open_orders[0].last_cancelled_at,
            persistent_state.open_orders[0].last_cancelled_at,
        );
    }
}
