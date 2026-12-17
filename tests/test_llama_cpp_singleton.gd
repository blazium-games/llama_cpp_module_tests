extends AutoworkTest

var _tmp_dir: String = ""
var _orig_verbose: bool = false


func _before_each() -> void:
	note_orphan_baseline()
	var singleton = Engine.get_singleton("LlamaCpp")
	if singleton:
		_orig_verbose = singleton.is_verbose_logging()
	_tmp_dir = OS.get_user_data_dir().path_join("autowork_llama_cpp_singleton_%d" % Time.get_ticks_usec())
	DirAccess.make_dir_recursive_absolute(_tmp_dir)


func _after_each() -> void:
	var singleton = Engine.get_singleton("LlamaCpp")
	if singleton:
		singleton.set_verbose_logging(_orig_verbose)
	_remove_dir_recursive(_tmp_dir)
	_tmp_dir = ""
	assert_no_new_orphans("No orphan nodes should remain after LlamaCpp singleton test")


func _remove_dir_recursive(path: String) -> void:
	if path.is_empty() or not DirAccess.dir_exists_absolute(path):
		return
	var da := DirAccess.open(path)
	if da == null:
		return
	da.list_dir_begin()
	var name := da.get_next()
	while not name.is_empty():
		if name != "." and name != "..":
			var child := path.path_join(name)
			if da.current_is_dir():
				_remove_dir_recursive(child)
			else:
				DirAccess.remove_absolute(child)
		name = da.get_next()
	da.list_dir_end()
	DirAccess.remove_absolute(path)


func _make_gguf_header(version: int, tensor_count: int, kv_count: int) -> PackedByteArray:
	var bytes := PackedByteArray()
	bytes.resize(24)
	bytes[0] = 0x47 # 'G'
	bytes[1] = 0x47 # 'G'
	bytes[2] = 0x55 # 'U'
	bytes[3] = 0x46 # 'F'
	bytes.encode_u32(4, version)
	bytes.encode_u64(8, tensor_count)
	bytes.encode_u64(16, kv_count)
	return bytes


func _write_bytes(path: String, bytes: PackedByteArray) -> bool:
	var f := FileAccess.open(path, FileAccess.WRITE)
	if f == null:
		return false
	f.store_buffer(bytes)
	f.close()
	return true


func test_classdb_registration_and_singleton() -> void:
	assert_true(ClassDB.class_exists("LlamaCpp"), "LlamaCpp should be registered in ClassDB")
	assert_true(ClassDB.class_exists("LlamaCppModel"), "LlamaCppModel should be registered in ClassDB")
	assert_true(ClassDB.class_exists("LlamaCppSession"), "LlamaCppSession should be registered in ClassDB")
	assert_true(ClassDB.class_exists("LlamaCppEmbeddings"), "LlamaCppEmbeddings should be registered in ClassDB")
	assert_true(ClassDB.is_parent_class("LlamaCppModel", "RefCounted"), "LlamaCppModel should inherit RefCounted")
	assert_true(ClassDB.is_parent_class("LlamaCppSession", "Node"), "LlamaCppSession should inherit Node")
	assert_true(ClassDB.is_parent_class("LlamaCppEmbeddings", "RefCounted"), "LlamaCppEmbeddings should inherit RefCounted")

	if ClassDB.class_exists("LlamaCppExportPlugin"):
		assert_true(ClassDB.is_parent_class("LlamaCppExportPlugin", "EditorExportPlugin"),
			"LlamaCppExportPlugin should inherit EditorExportPlugin")

	assert_true(Engine.has_singleton("LlamaCpp"), "LlamaCpp singleton should be registered")
	var singleton = Engine.get_singleton("LlamaCpp")
	assert_not_null(singleton, "Engine.get_singleton('LlamaCpp') should return instance")
	assert_is(singleton, "LlamaCpp", "Singleton should be of class LlamaCpp")


func test_singleton_api_methods() -> void:
	var singleton = Engine.get_singleton("LlamaCpp")
	var expected_methods := [
		"load_library",
		"unload_library",
		"is_library_loaded",
		"get_loaded_library_path",
		"get_last_error",
		"get_last_warnings",
		"get_system_info",
		"supports_gpu_offload",
		"supports_mmap",
		"supports_mlock",
		"get_max_devices",
		"set_verbose_logging",
		"is_verbose_logging",
		"get_available_devices",
		"validate_runtime",
		"validate_model_file",
	]
	for method_name in expected_methods:
		assert_has_method(singleton, method_name, "LlamaCpp should expose %s" % method_name)


func test_enum_constants() -> void:
	assert_eq(LlamaCpp.POOLING_UNSPECIFIED, -1, "POOLING_UNSPECIFIED should be -1")
	assert_eq(LlamaCpp.POOLING_NONE, 0, "POOLING_NONE should be 0")
	assert_eq(LlamaCpp.POOLING_MEAN, 1, "POOLING_MEAN should be 1")
	assert_eq(LlamaCpp.POOLING_CLS, 2, "POOLING_CLS should be 2")
	assert_eq(LlamaCpp.POOLING_LAST, 3, "POOLING_LAST should be 3")
	assert_eq(LlamaCpp.POOLING_RANK, 4, "POOLING_RANK should be 4")

	assert_eq(LlamaCpp.SPLIT_NONE, 0, "SPLIT_NONE should be 0")
	assert_eq(LlamaCpp.SPLIT_LAYER, 1, "SPLIT_LAYER should be 1")
	assert_eq(LlamaCpp.SPLIT_ROW, 2, "SPLIT_ROW should be 2")


func test_project_settings_defaults() -> void:
	assert_true(ProjectSettings.has_setting("llama_cpp/runtime/bin_dir"), "bin_dir setting should exist")
	assert_true(ProjectSettings.has_setting("llama_cpp/runtime/auto_load"), "auto_load setting should exist")
	assert_true(ProjectSettings.has_setting("llama_cpp/runtime/verify_sha256"), "verify_sha256 setting should exist")
	assert_true(ProjectSettings.has_setting("llama_cpp/runtime/verbose_logging"), "verbose_logging setting should exist")
	assert_true(ProjectSettings.has_setting("llama_cpp/export/bin_dir"), "export bin_dir setting should exist")
	assert_true(ProjectSettings.has_setting("llama_cpp/export/require_runtime"), "require_runtime setting should exist")

	assert_eq(ProjectSettings.get_setting("llama_cpp/runtime/bin_dir"), "", "runtime/bin_dir default should be empty")
	assert_eq(ProjectSettings.get_setting("llama_cpp/runtime/auto_load"), true, "runtime/auto_load default should be true")
	assert_eq(ProjectSettings.get_setting("llama_cpp/runtime/verify_sha256"), false, "runtime/verify_sha256 default should be false")
	assert_eq(ProjectSettings.get_setting("llama_cpp/runtime/verbose_logging"), false, "runtime/verbose_logging default should be false")
	assert_eq(ProjectSettings.get_setting("llama_cpp/export/bin_dir"), "res://llama_cpp/bin", "export/bin_dir default")
	assert_eq(ProjectSettings.get_setting("llama_cpp/export/require_runtime"), false, "export/require_runtime default should be false")


func test_verbose_logging_property() -> void:
	var singleton = Engine.get_singleton("LlamaCpp")
	singleton.verbose_logging = true
	assert_true(singleton.is_verbose_logging(), "verbose_logging setter should enable logging")
	assert_true(singleton.verbose_logging, "verbose_logging getter should reflect true")
	singleton.set_verbose_logging(false)
	assert_false(singleton.is_verbose_logging(), "set_verbose_logging(false) should disable logging")
	assert_false(singleton.verbose_logging, "verbose_logging getter should reflect false")


func test_unloaded_runtime_defaults() -> void:
	var singleton = Engine.get_singleton("LlamaCpp")
	if singleton.is_library_loaded():
		pending("Native llama runtime is pre-loaded in this environment; skipping unloaded defaults check")
		return

	assert_eq(singleton.get_loaded_library_path(), "", "Loaded path should be empty when unloaded")
	assert_typeof(singleton.get_system_info(), TYPE_STRING, "get_system_info should return String")
	assert_ne(singleton.get_system_info(), "", "get_system_info should describe unloaded state")
	assert_false(singleton.supports_gpu_offload(), "supports_gpu_offload should be false when unloaded")
	assert_false(singleton.supports_mmap(), "supports_mmap should be false when unloaded")
	assert_false(singleton.supports_mlock(), "supports_mlock should be false when unloaded")
	assert_eq(singleton.get_max_devices(), 0, "get_max_devices should be 0 when unloaded")
	var devices = singleton.get_available_devices()
	assert_typeof(devices, TYPE_ARRAY, "get_available_devices should return Array")
	assert_eq(devices.size(), 0, "get_available_devices should be empty when unloaded")
	assert_typeof(singleton.get_last_warnings(), TYPE_PACKED_STRING_ARRAY, "get_last_warnings should return PackedStringArray")


func test_load_library_invalid_paths() -> void:
	var singleton = Engine.get_singleton("LlamaCpp")
	if singleton.is_library_loaded():
		pending("Native llama runtime is pre-loaded; skipping invalid load_library error test")
		return

	var missing_path := _tmp_dir.path_join("does_not_exist_llama.so")
	var err_missing: int = singleton.load_library(missing_path)
	assert_ne(err_missing, OK, "load_library should fail for nonexistent path")
	assert_false(singleton.is_library_loaded(), "Library should remain unloaded after failure")
	assert_ne(singleton.get_last_error(), "", "get_last_error should explain missing library")

	var fake_lib := _tmp_dir.path_join("fake_llama.dll")
	assert_true(_write_bytes(fake_lib, "not a native library".to_utf8_buffer()), "Should write fake library file")
	var err_corrupt: int = singleton.load_library(fake_lib)
	assert_ne(err_corrupt, OK, "load_library should fail for non-binary file")
	assert_false(singleton.is_library_loaded(), "Library should remain unloaded after corrupt file")
	assert_ne(singleton.get_last_error(), "", "get_last_error should explain corrupt library")


func test_validate_runtime_missing_and_empty_dir() -> void:
	var singleton = Engine.get_singleton("LlamaCpp")
	var missing_dir := _tmp_dir.path_join("no_such_runtime_dir")
	var res_missing: Dictionary = singleton.validate_runtime(missing_dir)
	assert_false(bool(res_missing.get("ok", true)), "validate_runtime should fail for missing directory")
	assert_gt(Array(res_missing.get("errors", [])).size(), 0, "validate_runtime should report errors for missing dir")
	assert_has(res_missing, "loaded", "validate_runtime should include loaded key")

	var empty_dir := _tmp_dir.path_join("empty_runtime")
	DirAccess.make_dir_recursive_absolute(empty_dir)
	var res_empty: Dictionary = singleton.validate_runtime(empty_dir)
	assert_false(bool(res_empty.get("ok", true)), "validate_runtime should fail for empty directory")
	assert_ge(Array(res_empty.get("missing_files", [])).size(), 3, "Empty dir should report missing llama/ggml/ggml-base")
	assert_eq(String(res_empty.get("primary_lib", "nonempty")), "", "primary_lib should be empty for empty dir")


func test_validate_model_file_missing_valid_and_corrupt() -> void:
	var singleton = Engine.get_singleton("LlamaCpp")

	var res_missing: Dictionary = singleton.validate_model_file(_tmp_dir.path_join("missing.gguf"))
	assert_false(bool(res_missing.get("ok", true)), "Missing GGUF should fail validation")
	assert_gt(Array(res_missing.get("errors", [])).size(), 0, "Missing GGUF should report error")

	var valid_path := _tmp_dir.path_join("valid_tiny.gguf")
	assert_true(_write_bytes(valid_path, _make_gguf_header(3, 1, 0)))
	var res_valid: Dictionary = singleton.validate_model_file(valid_path)
	assert_true(bool(res_valid.get("ok", false)), "Valid GGUF v3 header should pass validation")
	assert_eq(int(res_valid.get("gguf_version", -1)), 3, "gguf_version should be 3")
	assert_eq(int(res_valid.get("tensor_count", -1)), 1, "tensor_count should be 1")
	assert_eq(int(res_valid.get("metadata_kv_count", -1)), 0, "metadata_kv_count should be 0")
	assert_ge(Array(res_valid.get("warnings", [])).size(), 1, "Zero metadata KVs should produce warning")

	var bad_magic := _make_gguf_header(3, 1, 1)
	bad_magic[0] = 0x58 # 'X'
	var bad_magic_path := _tmp_dir.path_join("bad_magic.gguf")
	assert_true(_write_bytes(bad_magic_path, bad_magic))
	assert_false(bool(singleton.validate_model_file(bad_magic_path).get("ok", true)), "Bad GGUF magic should fail")

	var old_ver_path := _tmp_dir.path_join("old_v1.gguf")
	assert_true(_write_bytes(old_ver_path, _make_gguf_header(1, 1, 1)))
	assert_false(bool(singleton.validate_model_file(old_ver_path).get("ok", true)), "GGUF v1 should fail validation")

	var zero_tensors_path := _tmp_dir.path_join("zero_tensors.gguf")
	assert_true(_write_bytes(zero_tensors_path, _make_gguf_header(3, 0, 1)))
	assert_false(bool(singleton.validate_model_file(zero_tensors_path).get("ok", true)), "GGUF with 0 tensors should fail")


func test_validate_model_file_split_shards() -> void:
	var singleton = Engine.get_singleton("LlamaCpp")
	var split_dir := _tmp_dir.path_join("split")
	DirAccess.make_dir_recursive_absolute(split_dir)

	var shard1 := split_dir.path_join("model-00001-of-00002.gguf")
	var shard2 := split_dir.path_join("model-00002-of-00002.gguf")
	assert_true(_write_bytes(shard1, _make_gguf_header(3, 1, 1)))

	var res_incomplete: Dictionary = singleton.validate_model_file(shard1)
	assert_false(bool(res_incomplete.get("ok", true)), "Incomplete split GGUF should fail")
	assert_false(bool(res_incomplete.get("split_shards_ok", true)), "split_shards_ok should be false when shard 2 is missing")
	assert_eq(int(res_incomplete.get("split_count", 0)), 2, "split_count should be 2")

	assert_true(_write_bytes(shard2, _make_gguf_header(3, 1, 1)))
	var res_complete: Dictionary = singleton.validate_model_file(shard1)
	assert_true(bool(res_complete.get("ok", false)), "Complete split GGUF should pass")
	assert_true(bool(res_complete.get("split_shards_ok", false)), "split_shards_ok should be true when all shards exist")
