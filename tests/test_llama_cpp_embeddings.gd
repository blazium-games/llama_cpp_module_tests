extends AutoworkTest


func _before_each() -> void:
	note_orphan_baseline()


func _after_each() -> void:
	assert_no_new_orphans("No orphan nodes should remain after LlamaCppEmbeddings test")


func test_embeddings_api_methods() -> void:
	var emb := LlamaCppEmbeddings.new()
	assert_not_null(emb, "LlamaCppEmbeddings should instantiate")
	assert_is(emb, "RefCounted", "LlamaCppEmbeddings should inherit RefCounted")

	var expected_methods := [
		"attach_model",
		"detach_model",
		"is_ready",
		"get_embedding_size",
		"get_last_error",
		"embed",
		"embed_batch",
	]
	for method_name in expected_methods:
		assert_has_method(emb, method_name, "LlamaCppEmbeddings should expose %s" % method_name)


func test_cosine_similarity_math() -> void:
	var a := PackedFloat32Array([1.0, 0.0, 0.0])
	var b := PackedFloat32Array([0.0, 1.0, 0.0])
	var opposite := PackedFloat32Array([-1.0, 0.0, 0.0])
	var scaled := PackedFloat32Array([3.0, 0.0, 0.0])
	var shorter := PackedFloat32Array([1.0, 0.0])
	var zero := PackedFloat32Array([0.0, 0.0, 0.0])
	var empty := PackedFloat32Array()

	assert_almost_eq(LlamaCppEmbeddings.cosine_similarity(a, a), 1.0, 0.0001, "Identical vectors have similarity 1.0")
	assert_almost_eq(LlamaCppEmbeddings.cosine_similarity(a, scaled), 1.0, 0.0001, "Positive scaled vectors have similarity 1.0")
	assert_almost_eq(LlamaCppEmbeddings.cosine_similarity(a, b), 0.0, 0.0001, "Orthogonal vectors have similarity 0.0")
	assert_almost_eq(LlamaCppEmbeddings.cosine_similarity(a, opposite), -1.0, 0.0001, "Opposite vectors have similarity -1.0")
	assert_eq(LlamaCppEmbeddings.cosine_similarity(a, shorter), 0.0, "Mismatched lengths should return 0.0")
	assert_eq(LlamaCppEmbeddings.cosine_similarity(zero, zero), 0.0, "Zero vectors should return 0.0")
	assert_eq(LlamaCppEmbeddings.cosine_similarity(empty, empty), 0.0, "Empty vectors should return 0.0")


func test_embeddings_unattached_error_paths() -> void:
	var emb := LlamaCppEmbeddings.new()
	assert_false(emb.is_ready(), "Fresh LlamaCppEmbeddings should not be ready")
	assert_eq(emb.get_embedding_size(), 0, "Unattached embedding_size should be 0")

	assert_ne(emb.attach_model(null, 512), OK, "attach_model(null) should fail")
	assert_ne(emb.get_last_error(), "", "attach_model(null) should set last_error")

	var unloaded_model := LlamaCppModel.new()
	assert_ne(emb.attach_model(unloaded_model, 512, 0, LlamaCpp.POOLING_MEAN), OK, "attach_model(unloaded) should fail")
	assert_ne(emb.get_last_error(), "", "attach_model(unloaded) should set last_error")

	var vec: PackedFloat32Array = emb.embed("hello world")
	assert_eq(vec.size(), 0, "embed() when unattached should return empty PackedFloat32Array")
	assert_ne(emb.get_last_error(), "", "embed() when unattached should set last_error")

	var batch: Array = emb.embed_batch(PackedStringArray(["first", "second"]))
	assert_eq(batch.size(), 2, "embed_batch() should return one entry per input text")
	assert_eq(PackedFloat32Array(batch[0]).size(), 0, "Unattached batch[0] should be empty")
	assert_eq(PackedFloat32Array(batch[1]).size(), 0, "Unattached batch[1] should be empty")

	emb.detach_model()
	assert_false(emb.is_ready(), "detach_model() should keep is_ready() false")
