package com.jarvis.assistant.voice

import android.content.Context
import okhttp3.OkHttpClient
import okhttp3.Request
import org.apache.commons.compress.archivers.ArchiveInputStream
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import org.apache.commons.compress.compressors.bzip2.BZip2CompressorInputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.util.zip.ZipInputStream

/** Downloads and unpacks the on-device voice models. */
object ModelDownloader {

    private const val VOSK_URL =
        "https://alphacephei.com/vosk/models/vosk-model-small-en-in-0.4.zip"

    /** Downloads the shared Vosk model for wake detection. */
    fun downloadWakeWord(context: Context, progress: (Int) -> Unit) {
        downloadVosk(context, progress)
    }

    /** Downloads the shared Vosk model for command recognition. */
    fun downloadSpeech(context: Context, progress: (Int) -> Unit) {
        downloadVosk(context, progress)
    }

    /** Downloads and installs the Indian English Vosk model. */
    private fun downloadVosk(
        context: Context,
        progress: (Int) -> Unit
    ) {
        if (VoskModelFiles.isInstalled(context)) {
            progress(100)
            return
        }

        val target = VoskModelFiles.dir(context)
        val tmp = File(context.cacheDir, "vosk-model.download")
        tmp.parentFile?.mkdirs()

        try {
            OkHttpClient().newCall(
                Request.Builder().url(VOSK_URL).build()
            ).execute().use { response ->

                if (!response.isSuccessful) {
                    throw IOException("Vosk download failed: HTTP ${response.code}")
                }

                val body = response.body
                    ?: throw IOException("Empty Vosk download")

                val total = body.contentLength()

                body.byteStream().use { input ->
                    tmp.outputStream().use { output ->
                        val buffer = ByteArray(64 * 1024)
                        var downloaded = 0L
                        var last = -1

                        while (true) {
                            val count = input.read(buffer)
                            if (count < 0) break

                            output.write(buffer, 0, count)
                            downloaded += count

                            val percent = if (total > 0) {
                                (downloaded * 90 / total).toInt()
                            } else 0

                            if (percent != last) {
                                last = percent
                                progress(percent)
                            }
                        }
                    }
                }
            }

            unpackZip(tmp, target)
            if (!VoskModelFiles.isInstalled(context)) {
                throw IOException("Vosk model installation is incomplete")
            }

            progress(100)

        } finally {
            tmp.delete()
        }
    }

    /** Safely extracts the ZIP, removing its top-level model directory. */
    internal fun unpackZip(file: File, target: File) {
        val staging = File(
            target.parentFile,
            target.name + ".new"
        ).apply {
            deleteRecursively()
            mkdirs()
        }

        val root = staging.canonicalPath + File.separator

        try {
            ZipInputStream(file.inputStream().buffered()).use { zip ->

                while (true) {
                    val entry = zip.nextEntry ?: break

                    val relative = entry.name.substringAfter('/', "")
                    if (relative.isEmpty()) continue

                    val outputFile = File(staging, relative)

                    if (!outputFile.canonicalPath.startsWith(root)) {
                        throw IOException("Unsafe ZIP entry: ${entry.name}")
                    }

                    if (entry.isDirectory) {
                        outputFile.mkdirs()
                    } else {
                        outputFile.parentFile?.mkdirs()
                        outputFile.outputStream().use { output ->
                            zip.copyTo(output)
                        }
                    }

                    zip.closeEntry()
                }
            }

            target.deleteRecursively()

            if (!staging.renameTo(target)) {
                throw IOException("Could not install Vosk model")
            }

        } finally {
            staging.deleteRecursively()
        }
    }

    /** Deletes everything except the specified files. */
    internal fun prune(dir: File, keep: Set<String>) {
    val keepPaths = keep.map {
        it.replace('\\', '/')
    }.toSet()

    dir.walkBottomUp().forEach { file ->
        if (file == dir) return@forEach

        val relative = file.relativeTo(dir)
            .path
            .replace(File.separatorChar, '/')

        val shouldKeep = if (file.isDirectory) {
            keepPaths.any { it.startsWith("$relative/") }
        } else {
            relative in keepPaths
        }

        if (!shouldKeep) {
            file.delete()
        }
    }
}

    /** Downloads the Kokoro voice model. Existing TAR.BZ2 support is preserved. */
    fun downloadKokoro(context: Context, progress: (Int) -> Unit) =
        download(
            context,
            Kokoro.MODEL_URL,
            Kokoro.modelDir(context),
            progress,
            ::openTarBz2
        )

    private fun download(
        context: Context,
        url: String,
        target: File,
        progress: (Int) -> Unit,
        open: (InputStream) -> ArchiveInputStream<*>,
    ) {
        val tmp = File(context.cacheDir, target.name + ".download")

        OkHttpClient().newCall(
            Request.Builder().url(url).build()
        ).execute().use { response ->

            if (!response.isSuccessful) {
                throw IOException("Download failed: HTTP ${response.code}")
            }

            val body = response.body
                ?: throw IOException("Empty download")

            val total = body.contentLength()

            body.byteStream().use { input ->
                tmp.outputStream().use { output ->
                    val buffer = ByteArray(64 * 1024)
                    var downloaded = 0L
                    var last = -1

                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break

                        output.write(buffer, 0, count)
                        downloaded += count

                        val percent = if (total > 0) {
                            (downloaded * 90 / total).toInt()
                        } else 0

                        if (percent != last) {
                            last = percent
                            progress(percent)
                        }
                    }
                }
            }
        }

        try {
            unpack(tmp, target, open)
        } finally {
            tmp.delete()
        }

        progress(100)
    }

    internal fun unpack(
        file: File,
        target: File,
        open: (InputStream) -> ArchiveInputStream<*>
    ) {
        val staging = File(
            target.parentFile,
            target.name + ".new"
        ).apply {
            deleteRecursively()
            mkdirs()
        }

        val root = staging.canonicalPath + File.separator

        try {
            open(file.inputStream()).use { archive ->
                while (true) {
                    val entry = archive.nextEntry ?: break
                    val relative = entry.name.substringAfter('/', "")

                    if (relative.isEmpty()) continue

                    val outputFile = File(staging, relative)

                    if (!outputFile.canonicalPath.startsWith(root)) {
                        throw IOException("Bad archive entry ${entry.name}")
                    }

                    if (entry.isDirectory) {
                        outputFile.mkdirs()
                    } else {
                        outputFile.parentFile?.mkdirs()
                        outputFile.outputStream().use {
                            archive.copyTo(it)
                        }
                    }
                }
            }

            target.deleteRecursively()

            if (!staging.renameTo(target)) {
                throw IOException("Could not install model")
            }

        } finally {
            staging.deleteRecursively()
        }
    }

    internal fun openTarBz2(input: InputStream): ArchiveInputStream<*> =
        TarArchiveInputStream(
            BZip2CompressorInputStream(input.buffered())
        )
}