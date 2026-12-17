extends AutoworkTest

var _tmp_dir: String = ""


func _before_each() -> void:
	note_orphan_baseline()
	_tmp_dir = OS.get_user_data_dir().path_join("autowork_llama_cpp_model_%d" % Time.get_ticks_usec())
	DirAccess.make_dir_recursive_absolute(_tmp_dir)


func _after_each() -> void:
	if not _tmp_dir.is_empty() and DirAccess.dir_exists_absolute(_tmp_dir):
		var da := DirAccess.open(_tmp_dir)
		if da != null:
			da.list_dir_begin()
			var name := da.get_next()
			while not name.is_empty():
				if name != "." and name != "..":
					DirAccess.remove_absolute(_tmp_dir.path_join(name))
				name = da.get_next()
			da.list_dir_end()
		DirAccess.remove_absolute(_tmp_dir)
	_tmp_dir = ""
	assert_no_new_orphans("No orphan nodes should remain after LlamaCppModel test")


func test_model_api_methods() -> void:
	var model := LlamaCppModel.new()
	assert_not_null(model, "LlamaCppModel should instantiate")
	assert_is(model, "RefCounted", "LlamaCppModel should inherit RefCounted")

	var expected_methods := [
		"load_from_file",
		"unload",
		"is_loaded",
		"get_model_path",
		"get_last_error",
		"get_description",
		"get_embedding_size",
		"get_train_context_size",
		"get_vocab_size",
		"get_layer_count",
		"get_model_info",
		"get_chat_template",
		"tokenize",
		"detokenize",
		"apply_chat_template",
	]
	for method_name in expected_methods:
		assert_has_method(model, method_name, "LlamaCppModel should expose %s" % method_name)


func test_model_unloaded_defaults() -> void:
	var model := LlamaCppModel.new()
	assert_false(model.is_loaded(), "Fresh model should not be loaded")
	assert_eq(model.get_model_path(), "", "Unloaded model path should be empty")
	assert_eq(model.get_description(), "", "Unloaded description should be empty")
	assert_eq(model.get_embedding_size(), 0, "Unloaded embedding size should be 0")
	assert_eq(model.get_train_context_size(), 0, "Unloaded train context size should be 0")
	assert_eq(model.get_vocab_size(), 0, "Unloaded vocab size should be 0")
	assert_eq(model.get_layer_count(), 0, "Unloaded layer count should be 0")
	assert_eq(model.get_model_info().size(), 0, "Unloaded model_info should be empty Dictionary")
	assert_eq(model.get_chat_template(), "", "Unloaded chat template should be empty")
	assert_eq(model.get_chat_template("chatml"), "", "Unloaded named chat template should be empty")
	assert_eq(model.unload(), OK, "unload() on unloaded model should return OK")


func test_model_unloaded_tokenize_detokenize_and_chat_template() -> void:
	var model := LlamaCppModel.new()

	var tokens: PackedInt32Array = model.tokenize("Hello, world!")
	assert_eq(tokens.size(), 0, "tokenize() on unloaded model should return empty PackedInt32Array")
	assert_ne(model.get_last_error(), "", "tokenize() on unloaded model should set last_error")

	var text: String = model.detokenize(PackedInt32Array([1, 2, 3]))
	assert_eq(text, "", "detokenize() on unloaded model should return empty String")
	assert_ne(model.get_last_error(), "", "detokenize() on unloaded model should set last_error")

	var formatted: String = model.apply_chat_template([{"role": "user", "content": "Hi"}])
	assert_eq(formatted, "", "apply_chat_template() on unloaded model should return empty String")
	assert_ne(model.get_last_error(), "", "apply_chat_template() on unloaded model should set last_error")


func test_model_load_from_file_invalid_and_missing() -> void:
	var model := LlamaCppModel.new()

	var err_missing: int = model.load_from_file(_tmp_dir.path_join("nonexistent_model.gguf"))
	assert_ne(err_missing, OK, "load_from_file should fail for nonexistent file")
	assert_false(model.is_loaded(), "Model should remain unloaded after failed load")
	assert_ne(model.get_last_error(), "", "Failed load_from_file should populate last_error")

	var corrupt_path := _tmp_dir.path_join("corrupt.gguf")
	var f := FileAccess.open(corrupt_path, FileAccess.WRITE)
	assert_not_null(f, "Should create corrupt GGUF test file")
	f.store_string("NOT_A_GGUF_FILE")
	f.close()

	var err_corrupt: int = model.load_from_file(corrupt_path, 0, true, false, LlamaCpp.SPLIT_NONE)
	assert_ne(err_corrupt, OK, "load_from_file should fail for corrupt file")
	assert_false(model.is_loaded(), "Model should remain unloaded after corrupt file")
	assert_ne(model.get_last_error(), "", "Failed corrupt load should populate last_error")
