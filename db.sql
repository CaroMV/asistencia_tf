-- ============================================================
--  BASE DE DATOS: asistencia_tf
--  Versión TensorFlow + RetinaFace
-- ============================================================
--
--  Ejecutar:
--    mysql -u root -p < db.sql
-- ============================================================

CREATE DATABASE IF NOT EXISTS asistencia_tf
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE asistencia_tf;

DROP TABLE IF EXISTS asistencias;
DROP TABLE IF EXISTS alumnos;

CREATE TABLE alumnos (
  id         INT          AUTO_INCREMENT PRIMARY KEY,
  nombre     VARCHAR(100) NOT NULL,
  apellido   VARCHAR(100) NOT NULL,
  rut        VARCHAR(12)  NOT NULL UNIQUE,
  curso      VARCHAR(20)  NOT NULL,
  foto_path  TEXT,
  creado_en  TIMESTAMP    DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE asistencias (
  id         INT      AUTO_INCREMENT PRIMARY KEY,
  alumno_id  INT      NOT NULL,
  fecha      DATE     NOT NULL,
  hora       TIME     NOT NULL,
  estado     ENUM('presente', 'tarde', 'ausente') NOT NULL DEFAULT 'presente',
  creado_en  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_alumno   FOREIGN KEY (alumno_id) REFERENCES alumnos(id) ON DELETE CASCADE,
  CONSTRAINT uq_dia      UNIQUE (alumno_id, fecha)
);

