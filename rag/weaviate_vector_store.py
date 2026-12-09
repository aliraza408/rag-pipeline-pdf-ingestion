import weaviate
from weaviate.classes.tenants import Tenant
from weaviate.classes.config import (
    Configure,
    DataType,
    Property,
    VectorDistances
)
import uuid
from weaviate.classes.query import Filter

# WEAVIATE CONNECTION

client = weaviate.connect_to_local(
    host="localhost",
    port=8080,
    grpc_port=50051
)


# Check whether Weaviate is ready
if not client.is_ready():
    raise ConnectionError("Weaviate server is not ready.")

print("Connected to Weaviate successfully!")


# COLLECTION CONFIGURATION
COLLECTION_NAME = "PDFChunks"


def create_collection():

    # Avoid creating the collection multiple times
    if client.collections.exists(COLLECTION_NAME):
        print(f"Collection '{COLLECTION_NAME}' already exists.")
        return client.collections.get(COLLECTION_NAME)


    collection = client.collections.create(
        name=COLLECTION_NAME,

        # Configure our own vectors and their index together
        vector_config=Configure.Vectors.self_provided(
            name="default",
            vector_index_config=Configure.VectorIndex.hnsw(
                distance_metric=VectorDistances.L2_SQUARED
            )
        ),

        # Define document chunk properties
        properties=[
            Property(name="chunk_id", data_type=DataType.TEXT),
            Property(name="content", data_type=DataType.TEXT),
            Property(name="document_id", data_type=DataType.TEXT),
            Property(name="user_id", data_type=DataType.TEXT),
            Property(name="organization_id", data_type=DataType.TEXT),
            Property(name="filename", data_type=DataType.TEXT),
        ],

        # Enable organization-level native multi-tenancy
        multi_tenancy_config=Configure.multi_tenancy(
            enabled=True,
            auto_tenant_creation=False
        )
    )


    print(f"Collection '{COLLECTION_NAME}' created successfully!")

    return collection


# Create or retrieve the collection
collection = create_collection()


def add_missing_properties():
    existing_properties = {
        prop.name
        for prop in collection.config.get().properties
    }

    new_properties = [
        Property(name="document_hash", data_type=DataType.TEXT),
        Property(name="element_id", data_type=DataType.TEXT),
        Property(name="element_order", data_type=DataType.INT),
        Property(name="page_number", data_type=DataType.INT),
        Property(name="last_page", data_type=DataType.INT),
        Property(name="content_type", data_type=DataType.TEXT),
        Property(name="part_number", data_type=DataType.INT),
        Property(name="table_id", data_type=DataType.TEXT),
        Property(name="section_id", data_type=DataType.INT),
        Property(name="row_start", data_type=DataType.INT),
        Property(name="row_end", data_type=DataType.INT),
    ]

    for prop in new_properties:
        if prop.name not in existing_properties:
            collection.config.add_property(prop)
            print(f"Added property: {prop.name}")

    print("Collection schema updated successfully!")


# Add any missing properties to the collection
add_missing_properties()


def create_organization_tenants(organization_ids):

    existing_tenants = collection.tenants.get()
    existing_names = set(existing_tenants.keys())

    new_tenants = []

    for organization_id in organization_ids:

        tenant_name = f"org_{organization_id}"

        if tenant_name not in existing_names:
            new_tenants.append(Tenant(name=tenant_name))
            print(f"Preparing tenant: {tenant_name}")
        else:
            print(f"Tenant already exists: {tenant_name}")

    if new_tenants:
        collection.tenants.create(tenants=new_tenants)
        print("New organization tenants created successfully!")

    return collection.tenants.get()


def store_embeddings(chunks, embeddings, organization_id):
    if len(chunks) != len(embeddings):
        raise ValueError(
            "The number of chunks and embeddings must be equal."
        )

    tenant_name = f"org_{organization_id}"

    tenant_collection = collection.with_tenant(tenant_name)

    with tenant_collection.batch.dynamic() as batch:
        for chunk, embedding in zip(chunks, embeddings):

            metadata = chunk.get("metadata", {})

            properties = {
                "chunk_id": str(chunk["chunk_id"]),
                "content": str(chunk["content"]),
                "document_id": str(metadata["document_id"]),
                "user_id": str(metadata["user_id"]),
                "organization_id": str(metadata["organization_id"]),
                "filename": str(metadata["filename"]),
            }

            # Preserve additional metadata
            metadata_fields = [
                "document_hash",
                "element_id",
                "element_order",
                "page_number",
                "last_page",
                "content_type",
                "part_number",
                "table_id",
                "section_id",
                "row_start",
                "row_end",
            ]

            for field in metadata_fields:
                value = metadata.get(field)

                if value is not None and value != "":
                    properties[field] = value

            # Generate a stable UUID for each chunk
            object_uuid = uuid.uuid5(
                uuid.NAMESPACE_URL,
                str(chunk["chunk_id"])
            )

            batch.add_object(
                properties=properties,
                vector=embedding,
                uuid=object_uuid
            )

    print(
        f"Stored {len(chunks)} chunks in tenant {tenant_name}"
    )


def get_document_chunks(
    document_id,
    user_id,
    organization_id
):
    tenant_name = f"org_{organization_id}"

    tenant_collection = collection.with_tenant(tenant_name)

    filters = (
        Filter.by_property("document_id").equal(str(document_id))
        &
        Filter.by_property("user_id").equal(str(user_id))
    )

    results = tenant_collection.query.fetch_objects(
        filters=filters,
        limit=10000
    )

    chunks = []

    for obj in results.objects:

        properties = obj.properties

        metadata = {
            key: value
            for key, value in properties.items()
            if key not in ["chunk_id", "content"]
        }

        chunks.append({
            "chunk_id": properties["chunk_id"],
            "content": properties["content"],
            "metadata": metadata
        })

    return chunks


#Semantic Search
def search_similar_chunks(
    query_embedding,
    document_ids,
    user_id,
    organization_id,
    user_role,
    limit=5
):
    """
    Perform semantic search inside the authenticated user's organization.

    Regular users can search only their own documents.
    Admins can search documents belonging to any user
    within their own organization.
    """

    if not document_ids:
        return []

    tenant_name = f"org_{organization_id}"
    tenant_collection = collection.with_tenant(tenant_name)

    # Match any of the selected document IDs.
    document_filters = [
        Filter.by_property("document_id").equal(str(document_id))
        for document_id in document_ids
    ]

    filters = (
        Filter.any_of(document_filters)
        &
        Filter.by_property("organization_id").equal(str(organization_id))
    )

    # Regular users can retrieve only their own chunks.
    # Admins can retrieve chunks from all users in their organization.
    if user_role.lower() != "admin":
        filters = (
            filters
            &
            Filter.by_property("user_id").equal(str(user_id))
        )

    results = tenant_collection.query.near_vector(
        near_vector=query_embedding,
        target_vector="default",
        filters=filters,
        limit=limit,
        return_properties=[
            "chunk_id",
            "content",
            "document_id",
            "user_id",
            "organization_id",
            "filename",
            "document_hash",
            "element_id",
            "element_order",
            "page_number",
            "last_page",
            "content_type",
            "part_number",
            "table_id",
            "section_id",
            "row_start",
            "row_end"
        ]
    )

    chunks = []

    for obj in results.objects:
        properties = obj.properties

        metadata = {
            key: value
            for key, value in properties.items()
            if key not in ["chunk_id", "content"]
        }

        chunks.append({
            "chunk_id": properties["chunk_id"],
            "content": properties["content"],
            "metadata": metadata
        })

    return chunks



# BM25 Keyword Search
def search_bm25_chunks(
    query,
    document_ids,
    user_id,
    organization_id,
    user_role,
    limit=5
):
    """
    Perform BM25 keyword search inside the authenticated
    user's organization.

    Regular users can search only their own documents.
    Admins can search documents belonging to any user
    within their own organization.
    """

    if not document_ids:
        return []

    tenant_name = f"org_{organization_id}"
    tenant_collection = collection.with_tenant(tenant_name)

    # Match any of the selected document IDs.
    document_filters = [
        Filter.by_property("document_id").equal(str(document_id))
        for document_id in document_ids
    ]

    filters = (
        Filter.any_of(document_filters)
        &
        Filter.by_property("organization_id").equal(str(organization_id))
    )

    # Regular users can retrieve only their own chunks.
    # Admins can retrieve chunks from all users in their organization.
    if user_role.lower() != "admin":
        filters = (
            filters
            &
            Filter.by_property("user_id").equal(str(user_id))
        )

    # Execute BM25 keyword search.
    results = tenant_collection.query.bm25(
        query=query,
        query_properties=["content"],
        filters=filters,
        limit=limit,
        return_properties=[
            "chunk_id",
            "content",
            "document_id",
            "user_id",
            "organization_id",
            "filename",
            "document_hash",
            "element_id",
            "element_order",
            "page_number",
            "last_page",
            "content_type",
            "part_number",
            "table_id",
            "section_id",
            "row_start",
            "row_end"
        ]
    )

    chunks = []

    for obj in results.objects:
        properties = obj.properties

        metadata = {
            key: value
            for key, value in properties.items()
            if key not in ["chunk_id", "content"]
        }

        chunks.append({
            "chunk_id": properties["chunk_id"],
            "content": properties["content"],
            "metadata": metadata
        })

    return chunks



# Hybrid Search (Semantic + BM25)
def search_hybrid_chunks(
    query,
    query_embedding,
    document_ids,
    user_id,
    organization_id,
    user_role,
    limit=5,
    alpha=0.5
):
    """
    Perform hybrid search using BM25 and vector similarity
    inside the authenticated user's organization.

    Regular users can search only their own documents.
    Admins can search documents belonging to any user
    within their own organization.
    """

    if not document_ids:
        return []

    tenant_name = f"org_{organization_id}"
    tenant_collection = collection.with_tenant(tenant_name)

    # Match any of the selected document IDs.
    document_filters = [
        Filter.by_property("document_id").equal(str(document_id))
        for document_id in document_ids
    ]

    filters = (
        Filter.any_of(document_filters)
        &
        Filter.by_property("organization_id").equal(str(organization_id))
    )

    # Regular users can retrieve only their own chunks.
    # Admins can retrieve chunks from all users in their organization.
    if user_role.lower() != "admin":
        filters = (
            filters
            &
            Filter.by_property("user_id").equal(str(user_id))
        )

    # Execute native Weaviate hybrid search.
    results = tenant_collection.query.hybrid(
        query=query,
        vector=query_embedding,
        target_vector="default",
        query_properties=["content"],
        alpha=alpha,
        filters=filters,
        limit=limit,
        return_properties=[
            "chunk_id",
            "content",
            "document_id",
            "user_id",
            "organization_id",
            "filename",
            "document_hash",
            "element_id",
            "element_order",
            "page_number",
            "last_page",
            "content_type",
            "part_number",
            "table_id",
            "section_id",
            "row_start",
            "row_end"
        ]
    )

    chunks = []

    for obj in results.objects:
        properties = obj.properties

        metadata = {
            key: value
            for key, value in properties.items()
            if key not in ["chunk_id", "content"]
        }

        chunks.append({
            "chunk_id": properties["chunk_id"],
            "content": properties["content"],
            "metadata": metadata
        })

    return chunks


def update_document_metadata(
    document_id,
    user_id,
    organization_id,
    filename
):
    """
    Update the filename metadata for all chunks
    belonging to a specific document in Weaviate.
    """

    tenant_name = f"org_{organization_id}"
    tenant_collection = collection.with_tenant(tenant_name)

    filters = (
        Filter.by_property("document_id").equal(str(document_id))
        &
        Filter.by_property("user_id").equal(str(user_id))
        &
        Filter.by_property("organization_id").equal(str(organization_id))
    )

    # Retrieve all matching document chunks.
    results = tenant_collection.query.fetch_objects(
        filters=filters,
        limit=10000
    )

    if not results.objects:
        print(f"No chunks found for document: {document_id}")
        return 0

    updated_count = 0

    # Update filename without changing content or vectors.
    for obj in results.objects:
        tenant_collection.data.update(
            uuid=obj.uuid,
            properties={
                "filename": filename
            }
        )

        updated_count += 1

    print(
        f"Updated filename for {updated_count} chunks "
        f"in tenant {tenant_name}"
    )

    return updated_count


def delete_document(document_id, user_id, organization_id):

    tenant_name = f"org_{organization_id}"
    tenant_collection = collection.with_tenant(tenant_name)

    filters = (
            Filter.by_property("document_id").equal(str(document_id))
            &
            Filter.by_property("user_id").equal(str(user_id))
            &
            Filter.by_property("organization_id").equal(str(organization_id))
    )

    results = tenant_collection.query.fetch_objects(
        filters=filters,
        limit=10000
    )

    if not results.objects:
        print(f"No chunks found for document: {document_id}")
        return 0

    object_ids = [obj.uuid for obj in results.objects]

    for object_id in object_ids:
        tenant_collection.data.delete_by_id(object_id)

    print(f"Deleted {len(object_ids)} chunks from {tenant_name}")

    return len(object_ids)


def _fetch_document_objects(
    document_id,
    user_id,
    organization_id,
    include_vector=False
):
    tenant_name = f"org_{organization_id}"

    tenant_collection = collection.with_tenant(tenant_name)

    filters = (
        Filter.by_property("document_id").equal(str(document_id))
        &
        Filter.by_property("user_id").equal(str(user_id))
    )

    response = tenant_collection.query.fetch_objects(
        filters=filters,
        limit=10000,
        include_vector=include_vector
    )

    return response.objects


def backup_document_embeddings(
    document_id,
    user_id,
    organization_id
):
    objects = _fetch_document_objects(
        document_id=document_id,
        user_id=user_id,
        organization_id=organization_id,
        include_vector=True
    )

    backup = []

    for obj in objects:
        vector = obj.vector

        # Extract the named vector
        if isinstance(vector, dict):
            vector = vector.get("default")

        if vector is None:
            raise ValueError(
                f"Vector missing for chunk {obj.properties['chunk_id']}"
            )

        backup.append({
            "chunk_id": obj.properties["chunk_id"],
            "content": obj.properties["content"],
            "metadata": {
                key: value
                for key, value in obj.properties.items()
                if key not in ["chunk_id", "content"]
            },
            "vector": vector
        })

    print(f"Backed up {len(backup)} chunks.")

    return backup


def restore_document_embeddings(
    document_id,
    user_id,
    organization_id,
    backup
):
    # Remove the currently stored version
    delete_document(
        document_id=document_id,
        user_id=user_id,
        organization_id=organization_id
    )

    if not backup:
        print("No backup data available.")
        return

    tenant_name = f"org_{organization_id}"
    tenant_collection = collection.with_tenant(tenant_name)

    with tenant_collection.batch.dynamic() as batch:
        for item in backup:

            properties = {
                "chunk_id": item["chunk_id"],
                "content": item["content"],
                **item["metadata"]
            }

            object_uuid = uuid.uuid5(
                uuid.NAMESPACE_URL,
                str(item["chunk_id"])
            )

            batch.add_object(
                properties=properties,
                vector=item["vector"],
                uuid=object_uuid
            )

    if tenant_collection.batch.failed_objects:
        raise RuntimeError(
            "Some chunks could not be restored."
        )

    print(f"Restored {len(backup)} chunks.")


def replace_document_embeddings(
    document_id,
    chunks,
    embeddings,
    user_id,
    organization_id
):
    if len(chunks) != len(embeddings):
        raise ValueError(
            "The number of chunks and embeddings must be equal."
        )

    # Preserve the original document
    backup = backup_document_embeddings(
        document_id=document_id,
        user_id=user_id,
        organization_id=organization_id
    )

    if not backup:
        raise ValueError(
            "Existing document chunks were not found."
        )

    try:
        # Remove the previous version
        delete_document(
            document_id=document_id,
            user_id=user_id,
            organization_id=organization_id
        )

        # Insert the new version
        store_embeddings(
            chunks=chunks,
            embeddings=embeddings,
            organization_id=organization_id
        )

        print("Document embeddings replaced successfully!")

    except Exception as original_error:

        print("Replacement failed. Attempting restoration...")

        try:
            restore_document_embeddings(
                document_id=document_id,
                user_id=user_id,
                organization_id=organization_id,
                backup=backup
            )

        except Exception as restore_error:
            raise RuntimeError(
                f"Replacement failed: {original_error}. "
                f"Restoration also failed: {restore_error}"
            ) from restore_error

        raise RuntimeError(
            "Replacement failed. Original document was restored."
        ) from original_error